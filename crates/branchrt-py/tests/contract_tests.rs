//! Pure-Rust contract tests for `branchrt-py`.
//!
//! No Python, no CUDA, no network: these exercise the same code paths the
//! `branchrt._native` extension exposes — generational handles (C1),
//! structured errors, DLPack import validation (D2/D3), and the mock engine
//! create → fork → execute → cancel path over `branchrt-sched`.

use branchrt_core::dtype::{DType, DeviceArch, TensorSpec};
use branchrt_core::ids::{ExecId, StateHandle, StateId};
use branchrt_core::ledger::MemoryLedgerConfig;
use branchrt_core::policy::{PrecisionPolicy, RetentionPolicy, TransferPolicy};
use branchrt_core::{BranchError, GoalSpec, ObjectiveSpec};
use branchrt_sched::executor::{ExecutionRequest, ExecutionStatus};
use branchrt_sched::mock::MockAdapter;
use branchrt_sched::CancelMode;

use branchrt_py::dlpack::{dtype_code, parse_dtype, DlpackImport, ImportExpectation};
use branchrt_py::engine::{AdapterFactory, EngineInner, MockAdapterFactory};
use branchrt_py::errors::StructuredError;
use branchrt_py::handles::HandleRegistry;

fn ledger() -> MemoryLedgerConfig {
    MemoryLedgerConfig::new(
        DeviceArch::Gb10Sm121,
        /* budget */ 16 << 20,
        /* margin */ 1 << 20,
        None,
    )
    .expect("ledger config")
}

fn request(num_candidates: usize, horizon: usize) -> ExecutionRequest {
    ExecutionRequest {
        obs_specs: vec![TensorSpec::new("obs", DType::F16, vec![256])],
        num_candidates,
        horizon,
        action_repeat: 1,
        chunk_size: None,
        precision: PrecisionPolicy::with_fp32_accum(DType::F32),
        transfer_policy: TransferPolicy::DeviceOnly,
        retention_policy: RetentionPolicy::FinalOnly,
        seed: 0xBADC0DE,
        goal: GoalSpec {
            goal_id: "g".to_string(),
            target_steps: None,
            layout: TensorSpec::new("goal", DType::F32, vec![1]),
        },
        objective: ObjectiveSpec::MeanNegL1 { view_weights: None },
        max_step_calls: None,
    }
}

// ---------- handles -------------------------------------------------------

#[test]
fn handles_generation_checks_and_expiry() {
    let mut reg: HandleRegistry<u32> = HandleRegistry::new();
    let h = reg.insert(42);
    assert_eq!(*reg.get(&h).unwrap(), 42);

    // Releasing tombstones the slot: same handle now fails.
    reg.release(&h).unwrap();
    let err = reg.get(&h).unwrap_err();
    assert_eq!(err.code().as_str(), "handle_expired");
    assert!(matches!(
        err,
        BranchError::HandleExpired {
            actual_gen: None,
            ..
        }
    ));

    // A fabricated stale generation also fails closed.
    let h2 = reg.insert(7);
    let stale = StateHandle::new(h2.id, h2.generation + 1);
    assert!(matches!(
        reg.get(&stale),
        Err(BranchError::HandleExpired { .. })
    ));
}

// ---------- structured errors ----------------------------------------------

#[test]
fn structured_errors_carry_stable_codes() {
    let cases = [
        (
            BranchError::UnexpectedHostCopy {
                op: "step_batch".into(),
                bytes: 64,
                max_allowed_bytes: 0,
            },
            "unexpected_host_copy",
        ),
        (
            BranchError::ShapeOrStrideMismatch { detail: "x".into() },
            "shape_or_stride_mismatch",
        ),
        (
            BranchError::InvalidConfig { detail: "x".into() },
            "invalid_config",
        ),
    ];
    for (e, code) in cases {
        let s = StructuredError::from(&e);
        assert_eq!(s.code, code);
        assert!(!s.message.is_empty());
        assert!(!s.suggested_action.is_empty());
    }
}

// ---------- dlpack ----------------------------------------------------------

fn cuda_f16(shape: Vec<i64>) -> DlpackImport {
    DlpackImport {
        device_code: 2, // kDLCUDA
        device_id: 0,
        dtype: DType::F16,
        shape,
        strides: None,
        byte_offset: 0,
        alignment: 16,
        read_only: false,
    }
}

fn expect_cuda_f16() -> ImportExpectation {
    ImportExpectation {
        device: branchrt_arena::dlpack::DlDeviceType::Cuda,
        device_id: 0,
        dtype: DType::F16,
        min_alignment: 16,
    }
}

#[test]
fn dlpack_import_validates_and_propagates_read_only() {
    let mut ok = cuda_f16(vec![4, 8]);
    ok.read_only = true;
    let spec = ok.validate(&expect_cuda_f16()).expect("valid import");
    assert!(spec.read_only);
    assert_eq!(
        spec.export_flags(),
        branchrt_arena::dlpack::DLPACK_FLAG_BITMASK_READ_ONLY
    );

    // Wrong device id → closed fail.
    let mut bad = cuda_f16(vec![4]);
    bad.device_id = 1;
    assert!(matches!(
        bad.validate(&expect_cuda_f16()),
        Err(BranchError::ShapeOrStrideMismatch { .. })
    ));

    // Wrong dtype → no implicit cast.
    let mut bad = cuda_f16(vec![4]);
    bad.dtype = DType::F32;
    assert!(matches!(
        bad.validate(&expect_cuda_f16()),
        Err(BranchError::ShapeOrStrideMismatch { .. })
    ));

    // Non-contiguous strides → rejected, never silently fixed.
    let mut bad = cuda_f16(vec![4, 8]);
    bad.strides = Some(vec![16, 2]);
    assert!(matches!(
        bad.validate(&expect_cuda_f16()),
        Err(BranchError::ShapeOrStrideMismatch { .. })
    ));

    // Under-aligned pointer → rejected.
    let mut bad = cuda_f16(vec![4]);
    bad.alignment = 4;
    assert!(matches!(
        bad.validate(&expect_cuda_f16()),
        Err(BranchError::ShapeOrStrideMismatch { .. })
    ));

    // Unknown device code → BackendUnavailable.
    let mut bad = cuda_f16(vec![4]);
    bad.device_code = 99;
    assert!(matches!(
        bad.validate(&expect_cuda_f16()),
        Err(BranchError::BackendUnavailable { .. })
    ));
}

#[test]
fn dlpack_dtype_codes_round_trip() {
    assert_eq!(parse_dtype(2, 32).unwrap(), DType::F32);
    assert_eq!(parse_dtype(2, 16).unwrap(), DType::F16);
    assert_eq!(parse_dtype(4, 16).unwrap(), DType::Bf16);
    assert_eq!(parse_dtype(0, 64).unwrap(), DType::I64);
    assert_eq!(parse_dtype(6, 8).unwrap(), DType::Bool);
    assert_eq!(dtype_code(DType::Bool), Some((6, 8)));
    assert!(parse_dtype(6, 1).is_err());
    assert!(parse_dtype(7, 128).is_err());
}

// ---------- engine (mock backend) --------------------------------------------

#[test]
fn engine_create_fork_execute_cancel_mock_path() {
    let factory = MockAdapterFactory::default();
    let adapter = factory.build("mock-v0").expect("mock builds");
    let mut eng = EngineInner::new(adapter, ledger());

    // create_state → generational handle.
    let root = eng
        .create_state(&[TensorSpec::new("obs", DType::F16, vec![256])])
        .expect("encode");

    // fork_state → N children, each a distinct handle.
    let kids = eng.fork_state(&root, 4).expect("fork");
    assert_eq!(kids.len(), 4);
    assert!(kids.iter().all(|k| k.id != root.id));

    // Releasing a child then using it fails with handle_expired.
    eng.release_state(&kids[0]).expect("release");
    assert!(matches!(
        eng.release_state(&kids[0]),
        Err(BranchError::HandleExpired { .. })
    ));

    // execute completes: every candidate scored, ledger back to baseline.
    let res = eng
        .execute(&request(8, 3), &eng.new_token())
        .expect("execute");
    assert_eq!(res.status, ExecutionStatus::Completed);
    assert_eq!(res.completed_candidates, 8);
    assert_eq!(res.scores.len(), 8);
    assert!(res.scores.iter().all(Option::is_some));
    assert_eq!(res.step_calls, 8 * 3);
    assert_eq!(res.host_copy_bytes, 0);
    assert!(res.zero_leak);

    // Chunk-size invariance (N2): same seed, explicit chunk → same scores.
    let mut req = request(8, 3);
    req.chunk_size = Some(3);
    let res2 = eng.execute(&req, &eng.new_token()).expect("chunked");
    assert_eq!(res.scores, res2.scores);

    // Pre-cancelled token → cooperative cancel at first boundary.
    let tok = eng.new_token();
    tok.cancel(CancelMode::GracefulChunk);
    let res3 = eng.execute(&request(8, 3), &tok).expect("cancelled run");
    assert_eq!(res3.status, ExecutionStatus::Cancelled);
    assert!(res3.zero_leak);

    // next_exec_id predicted ids correctly.
    let predicted = eng.next_exec_id();
    let res4 = eng.execute(&request(2, 1), &eng.new_token()).expect("run");
    assert_eq!(res4.exec_id, predicted);

    // cancel() of an already-finished exec returns false.
    assert!(!eng.cancel(res4.exec_id, CancelMode::GracefulChunk));
    assert!(!eng.cancel(ExecId::new(999), CancelMode::AbortStep));
}

#[test]
fn engine_fail_closed_paths() {
    // Host-sync adapter under DeviceOnly → UnexpectedHostCopy before planning.
    let mut adapter = MockAdapter::new(1 << 10, 1 << 10);
    adapter.capabilities.host_sync_ops_per_step = 1;
    let mut eng = EngineInner::new(adapter, ledger());
    let err = eng.execute(&request(4, 2), &eng.new_token()).unwrap_err();
    assert_eq!(err.code().as_str(), "unexpected_host_copy");

    // Budget too small → admission rejection, not a mid-run failure.
    let tight = MemoryLedgerConfig::new(DeviceArch::Gb10Sm121, 64, 0, None).unwrap();
    let adapter = MockAdapterFactory {
        fixed_bytes: 1 << 20,
        per_candidate_bytes: 1 << 20,
    }
    .build("mock-v0")
    .unwrap();
    let mut eng = EngineInner::new(adapter, tight);
    let err = eng.execute(&request(4, 2), &eng.new_token()).unwrap_err();
    assert_eq!(err.code().as_str(), "insufficient_memory_budget");
    assert!(err.is_retryable());

    // Step-call budget → BudgetExceeded.
    let adapter = MockAdapterFactory::default().build("mock-v0").unwrap();
    let mut eng = EngineInner::new(adapter, ledger());
    let mut req = request(4, 4);
    req.max_step_calls = Some(5);
    let err = eng.execute(&req, &eng.new_token()).unwrap_err();
    assert_eq!(err.code().as_str(), "budget_exceeded");

    // fork_state on a fabricated handle → HandleExpired.
    let stale = StateHandle::new(StateId::new(77), 1);
    let adapter = MockAdapterFactory::default().build("mock-v0").unwrap();
    let mut eng = EngineInner::new(adapter, ledger());
    assert!(matches!(
        eng.fork_state(&stale, 2),
        Err(BranchError::HandleExpired { .. })
    ));
}

/// Hook that never reports completion — proves `EngineInner` drives
/// reclamation through its configured gate, not a hardcoded instant drain.
struct EventNeverReady;
impl branchrt_sched::executor::ReclaimHook for EventNeverReady {
    fn event_complete(&mut self, _e: branchrt_core::EventId) -> bool {
        false
    }
}

#[test]
fn engine_inner_honors_configured_reclaim_hook() {
    let adapter = MockAdapterFactory::default().build("mock-v0").unwrap();
    let mut eng = EngineInner::with_reclaim_hook(adapter, ledger(), Box::new(EventNeverReady));
    let res = eng
        .execute(&request(4, 2), &eng.new_token())
        .expect("execute");
    assert_eq!(res.status, ExecutionStatus::Completed);
    // The never-ready hook must leave bytes in PendingRelease — if the engine
    // still hardcoded instant drain, zero_leak would wrongly report true.
    assert!(!res.zero_leak);
    let pending_after_first = eng.ledger().pending_release_buckets();
    assert_ne!(
        pending_after_first,
        branchrt_core::ledger::MemoryBuckets::zero()
    );

    // Swapping the gate mid-life takes effect on the next execution: exec2's
    // own releases reclaim instantly under EventReadyNow, so pending bytes do
    // not grow — only exec1's leftovers remain charged (Invariant M4: stale
    // pending reservations keep their guarding events; nothing re-polls them
    // inside a later execute).
    eng.set_reclaim_hook(Box::new(branchrt_sched::EventReadyNow));
    let res2 = eng
        .execute(&request(4, 2), &eng.new_token())
        .expect("execute");
    assert_eq!(res2.status, ExecutionStatus::Completed);
    assert_eq!(eng.ledger().pending_release_buckets(), pending_after_first);
    assert!(!res2.zero_leak);
}

#[test]
fn adapter_factory_seam_is_generic() {
    // The engine is parameterized over the adapter type — a Python callback
    // adapter (python feature) or a native CUDA adapter drops in without
    // touching this module.
    fn accepts<A: branchrt_core::WorldModelAdapter>(_e: &EngineInner<A>) {}
    let adapter = MockAdapterFactory::default().build("mock-v0").unwrap();
    let eng = EngineInner::new(adapter, ledger());
    accepts(&eng);
}
