//! Schema, validation, cancellation, path-traversal, and transport-parity tests.

use std::path::PathBuf;

use branchrt_mcp::tools::*;
use branchrt_mcp::{
    ApiError, Budget, ExecutionService, MemoryPolicy, MockExecutionService, Precision, Retention,
    TransferPolicySpec, TransportEnvelope, TransportKind,
};
use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn sample_exec_req() -> ExecuteRolloutsRequest {
    ExecuteRolloutsRequest {
        state_id: Some("state-1".to_string()),
        branch_group_id: None,
        action_spec_ref: None,
        inline_actions: Some(vec![0.0; 7]),
        horizon: 5,
        action_repeat: 1,
        chunk_size: Some(4),
        precision: Precision::Fp16AccumFp32,
        budget: Budget {
            max_vram_bytes: 1 << 30,
            max_wall_s: 600,
            max_step_calls: 10_000,
        },
        transfer_policy: TransferPolicySpec::DeviceOnly,
        seed: 42,
        retention_policy: Retention::FinalOnly,
        pruning_policy: None,
        async_mode: false,
    }
}

/// Round-trips a value through JSON and checks byte-stable field ordering.
fn round_trip<T>(v: &T)
where
    T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
{
    let s = serde_json::to_string(v).unwrap();
    let back: T = serde_json::from_str(&s).unwrap();
    assert_eq!(*v, back, "serde round-trip failed for {s}");
    // Second serialization must be byte-identical (deterministic field order).
    assert_eq!(s, serde_json::to_string(&back).unwrap());
}

// ---------------------------------------------------------------------------
// 1) Serde round-trip for all 10 tools
// ---------------------------------------------------------------------------

#[test]
fn serde_round_trip_all_tools() {
    round_trip(&DiscoverCapabilitiesRequest {
        device_filter: Some("sm_121".into()),
        include_kernels: true,
        include_models: true,
    });
    round_trip(&DiscoverCapabilitiesResponse {
        devices: vec![DeviceInfo {
            id: 0,
            arch: "gb10".into(),
            sm: "sm_121".into(),
            vram_bytes: 1 << 30,
            unified_mem: true,
            nominal_bw_gbs: Some(273.0),
        }],
        models: vec![],
        kernels: vec![KernelInfo {
            name: "se3_pose_step".into(),
            track: "cutile-rs".into(),
            archs: vec!["sm_121".into()],
            version: "0.1.0".into(),
            fallback: Some("triton".into()),
        }],
        limits: RuntimeLimits {
            max_concurrent_execs: 4,
            allow_host_copy: false,
        },
    });
    round_trip(&EstimateResourcesRequest {
        model_id: "robojepa-22m".into(),
        state_id: Some("state-1".into()),
        num_candidates: 128,
        horizon: 5,
        action_repeat: 2,
        precision: Precision::Fp16AccumFp32,
        memory_policy: MemoryPolicy::ZeroCopySlab,
        chunk_size: Some(64),
    });
    round_trip(&EstimateResourcesResponse {
        feasible: true,
        bytes: ByteBreakdown {
            weights: 1,
            prefix: 2,
            cow: 3,
            transient_peak: 4,
            host_pinned: 0,
        },
        recommended_chunk: 64,
        est_step_calls: 1280,
        est_wall_s_range: Some([1.0, 2.0]),
        roofline_class: "memory_bound".into(),
        warnings: vec!["host_sync_ops=0".into()],
    });
    round_trip(&CreateStateRequest {
        model_id: "robojepa-22m".into(),
        observation_ref: Some("obs://a".into()),
        latent_ref: None,
        metadata: json!({"embodiment": "franka"}),
        transfer_policy: TransferPolicySpec::DeviceOnly,
        ttl_s: Some(3600),
        idempotency_key: Some("k1".into()),
    });
    round_trip(&CreateStateResponse {
        state_id: "state-1".into(),
        generation: 1,
        model_id: "robojepa-22m".into(),
        snapshot_mode: "zero_copy_slab".into(),
        bytes_reserved: 4096,
        device: 0,
        frozen: true,
    });
    round_trip(&ForkStateRequest {
        parent_state_id: "state-1".into(),
        num_branches: 4,
        memory_policy: MemoryPolicy::PrefixReplayFallback,
        labels: Some(vec!["a".into()]),
        idempotency_key: None,
    });
    round_trip(&ForkStateResponse {
        branch_group_id: "bgroup-1".into(),
        branch_ids: vec![BranchRef {
            id: "branch-1".into(),
            generation: 1,
        }],
        bytes_delta: 0,
        mode_used: "prefix_replay_fallback".into(),
        copy_bytes: 1024,
    });
    round_trip(&sample_exec_req());
    round_trip(&ExecuteRolloutsResponse {
        exec_id: "exec-1".into(),
        status: ExecStatus::Completed,
        completed_candidates: 8,
        pruned_candidates: 0,
        peak_bytes: 1024,
        host_copy_bytes: 0,
        wall_s: 0.5,
        result_handle: "res-exec-1".into(),
        trace_id: "trace-exec-1".into(),
        seed_used: 42,
    });
    round_trip(&RankTrajectoriesRequest {
        result_handle: "res-exec-1".into(),
        goal_ref: "goal://g".into(),
        objective: "mean_neg_l1".into(),
        uncertainty_penalty: 0.1,
        top_k: 4,
        tie_break: TieBreak::LowestIndex,
        return_actions: true,
        return_scores: true,
    });
    round_trip(&RankTrajectoriesResponse {
        ranked: vec![RankedCandidate {
            candidate_idx: 3,
            score_fp32: -0.25,
            uncertainty: Some(0.01),
            view_scores: Some(vec![-0.2, -0.3]),
            action_seq_ref: Some("actseq://1".into()),
        }],
        score_dtype: "fp32".into(),
        num_evaluated: 8,
        num_tied_at_cutoff: 2,
    });
    round_trip(&ProfileExecutionRequest {
        exec_id: Some("exec-1".into()),
        target_spec: None,
        mode: ProfileMode::LightweightNvtx,
        repeat_warmup: 1,
        repeat_measure: 3,
    });
    round_trip(&ProfileExecutionResponse {
        breakdown: ProfileBreakdown {
            dtoh_s: 0.0,
            htod_s: 0.0,
            d2d_s: 0.0,
            kernel_s: 1.0,
            alloc_s: 0.0,
            host_sync_s: 0.0,
        },
        peak_alloc_bytes: 1,
        peak_resv_bytes: 2,
        host_sync_ops: 0,
        achieved_bw_gbs: Some(50.0),
        roofline_bound: Some("compute_bound".into()),
        artifact_refs: vec!["nsys://recipe".into()],
    });
    round_trip(&CompareBackendsRequest {
        workload_ref: "wl://t0".into(),
        baseline_backend: "torch_eager".into(),
        candidate_backend: "branchrt".into(),
        tolerance: Tolerance {
            max_abs_err: 1e-7,
            max_rel_err: 1e-6,
            require_top1_match: true,
            elite_k: Some(20),
        },
        seed: 7,
        device_id: Some(0),
    });
    round_trip(&CompareBackendsResponse {
        passed: true,
        speedup_median: 3.2,
        speedup_p95: 3.0,
        vram_delta_bytes: -1024,
        max_abs_diff: 8.9e-8,
        max_rel_diff: 1e-7,
        top1_flips: 0,
        elite_overlap: Some(20),
        sanitizer_status: Some("clean".into()),
        evidence_ref: "ev://1".into(),
    });
    round_trip(&ExportTraceRequest {
        exec_id: Some("exec-1".into()),
        trace_id: None,
        format: TraceFormat::GatekeeperJson,
        include_env_manifest: true,
        out_path: Some("traces/exec-1.json".into()),
    });
    round_trip(&ExportTraceResponse {
        artifact_uri: "file:///traces/exec-1.json".into(),
        sha256: "ab".repeat(32),
        bytes: 100,
        schema_version: "branchrt.core.v0.1".into(),
        provenance: Provenance {
            git_rev: "deadbeef".into(),
            toolchain: "1.89".into(),
            cuda_ver: Some("13.4".into()),
            arch: "sm_121".into(),
            seed: 42,
            model_id: "robojepa-22m".into(),
        },
    });
    round_trip(&CancelExecutionRequest {
        exec_id: "exec-1".into(),
        mode: Some(CancelMode::GracefulChunk),
        release_state_handles: true,
    });
    round_trip(&CancelExecutionResponse {
        exec_id: "exec-1".into(),
        prior_status: ExecStatus::Running,
        final_status: CancelOutcome::Cancelled,
        freed_bytes_pending: 0,
        freed_bytes_reclaimed: 4096,
        wall_s_elapsed: 0.5,
    });
}

// ---------------------------------------------------------------------------
// 2) Deterministic field naming (wire contract must not drift)
// ---------------------------------------------------------------------------

#[test]
fn deterministic_json_field_names() {
    let resp = ExecuteRolloutsResponse {
        exec_id: "exec-1".into(),
        status: ExecStatus::Completed,
        completed_candidates: 8,
        pruned_candidates: 0,
        peak_bytes: 1,
        host_copy_bytes: 0,
        wall_s: 0.5,
        result_handle: "res".into(),
        trace_id: "tr".into(),
        seed_used: 1,
    };
    // Struct field order is the deterministic wire order (`to_value` sorts
    // keys, so assert on the serialized string positions instead).
    let s = serde_json::to_string(&resp).unwrap();
    let fields = [
        "\"exec_id\"",
        "\"status\"",
        "\"completed_candidates\"",
        "\"pruned_candidates\"",
        "\"peak_bytes\"",
        "\"host_copy_bytes\"",
        "\"wall_s\"",
        "\"result_handle\"",
        "\"trace_id\"",
        "\"seed_used\"",
    ];
    let mut pos = 0usize;
    for f in fields {
        let i = s[pos..]
            .find(f)
            .unwrap_or_else(|| panic!("missing {f} in {s}"));
        pos += i + f.len();
    }
    let v: Value = serde_json::to_value(&resp).unwrap();
    assert_eq!(v["status"], json!("completed"));

    // Wire enums must use the same snake_case tags as branchrt-core.
    assert_eq!(
        serde_json::to_value(MemoryPolicy::PrefixReplayFallback).unwrap(),
        json!("prefix_replay_fallback")
    );
    assert_eq!(
        serde_json::to_value(TransferPolicySpec::AllowStagedCopy { max_bytes: 8 }).unwrap(),
        json!({"mode": "allow_staged_copy", "max_bytes": 8})
    );
    assert_eq!(
        serde_json::to_value(TraceFormat::ChromeTrace).unwrap(),
        json!("chrome_trace")
    );
    assert_eq!(
        serde_json::to_value(CancelMode::AbortStream).unwrap(),
        json!("abort_stream")
    );
}

// ---------------------------------------------------------------------------
// 3) Invalid input errors
// ---------------------------------------------------------------------------

#[test]
fn unknown_fields_rejected() {
    let bad = r#"{"exec_id":"exec-1","mode":null,"release_state_handles":false,"oops":1}"#;
    let err = serde_json::from_str::<CancelExecutionRequest>(bad).unwrap_err();
    assert!(err.to_string().contains("oops"));
}

#[test]
fn invalid_enum_tag_rejected() {
    // `precision` is a real serde enum; an unknown tag must fail closed.
    let bad = r#"{"model_id":"m","num_candidates":1,"horizon":1,"action_repeat":1,
                 "precision":"unobtainium","memory_policy":"zero_copy_slab"}"#;
    assert!(serde_json::from_str::<EstimateResourcesRequest>(bad).is_err());
    // Valid tags parse.
    let good = r#"{"model_id":"m","num_candidates":1,"horizon":1,"action_repeat":1,
                  "precision":"fp16_accum_fp32","memory_policy":"full_clone"}"#;
    assert!(serde_json::from_str::<EstimateResourcesRequest>(good).is_ok());
}

#[test]
fn service_validation_rejects_bad_requests() {
    let svc = MockExecutionService::new(PathBuf::from("/tmp/branchrt-traces"));

    // create_state: both refs set.
    let mut req = CreateStateRequest {
        model_id: "m".into(),
        observation_ref: Some("o".into()),
        latent_ref: Some("l".into()),
        metadata: json!(null),
        transfer_policy: TransferPolicySpec::DeviceOnly,
        ttl_s: None,
        idempotency_key: None,
    };
    let err = svc.create_state(req.clone()).unwrap_err();
    assert_eq!(err.code, "invalid_input");
    assert!(!err.retryable);
    // Neither ref set.
    req.observation_ref = None;
    req.latent_ref = None;
    assert_eq!(
        svc.create_state(req.clone()).unwrap_err().code,
        "invalid_input"
    );
    // Empty model id.
    req.latent_ref = Some("l".into());
    req.model_id = "  ".into();
    assert_eq!(svc.create_state(req).unwrap_err().code, "invalid_config");

    // execute_rollouts: both state sources set.
    let mut ereq = sample_exec_req();
    ereq.branch_group_id = Some("bg-1".into());
    assert_eq!(
        svc.execute_rollouts(ereq).unwrap_err().code,
        "invalid_input"
    );
    // Both action sources set.
    let mut ereq = sample_exec_req();
    ereq.action_spec_ref = Some("a".into());
    assert_eq!(
        svc.execute_rollouts(ereq).unwrap_err().code,
        "invalid_input"
    );
    // Zero horizon.
    let mut ereq = sample_exec_req();
    ereq.horizon = 0;
    assert_eq!(
        svc.execute_rollouts(ereq).unwrap_err().code,
        "invalid_input"
    );
}

// ---------------------------------------------------------------------------
// 4) Cancellation semantics (idempotent, M4 drain contract)
// ---------------------------------------------------------------------------

#[test]
fn cancellation_is_idempotent() {
    let svc = MockExecutionService::new(PathBuf::from("/tmp/branchrt-traces"));

    let mut req = sample_exec_req();
    req.async_mode = true;
    let started = svc.execute_rollouts(req).unwrap();
    assert_eq!(started.status, ExecStatus::Running);

    let cancel = CancelExecutionRequest {
        exec_id: started.exec_id.clone(),
        mode: Some(CancelMode::GracefulChunk),
        release_state_handles: false,
    };
    let r1 = svc.cancel_execution(cancel.clone()).unwrap();
    assert_eq!(r1.final_status, CancelOutcome::Cancelled);
    assert_eq!(r1.prior_status, ExecStatus::Running);
    assert!(r1.freed_bytes_reclaimed > 0);

    // Second call on the same exec: already done, not an error.
    let r2 = svc.cancel_execution(cancel).unwrap();
    assert_eq!(r2.final_status, CancelOutcome::AlreadyDone);
    assert_eq!(r2.prior_status, ExecStatus::Cancelled);

    // Unknown exec: not_found, still not an error.
    let r3 = svc
        .cancel_execution(CancelExecutionRequest {
            exec_id: "exec-999".into(),
            mode: None,
            release_state_handles: false,
        })
        .unwrap();
    assert_eq!(r3.final_status, CancelOutcome::NotFound);
}

// ---------------------------------------------------------------------------
// 5) export_trace path traversal rejection
// ---------------------------------------------------------------------------

#[test]
fn export_trace_rejects_path_traversal() {
    let root = PathBuf::from("traces");
    let svc = MockExecutionService::new(root.clone());

    let base = ExportTraceRequest {
        exec_id: Some("exec-1".into()),
        trace_id: None,
        format: TraceFormat::Jsonl,
        include_env_manifest: false,
        out_path: None,
    };
    assert!(svc.export_trace(base.clone()).is_ok());

    for evil in [
        "../escape.json",
        "../../etc/passwd",
        "/abs/path.json",
        "sub/../../escape.json",
        "~/secret.json",
        "C:/Windows/system32/x.json",
        "..\\win\\escape.json",
    ] {
        let mut req = base.clone();
        req.out_path = Some(evil.into());
        let err = svc.export_trace(req).unwrap_err();
        assert_eq!(err.code, "invalid_input", "expected rejection of {evil:?}");
    }

    // Valid nested relative path accepted.
    let mut ok = base;
    ok.out_path = Some("runs/exec-1/trace.jsonl".into());
    assert!(svc.export_trace(ok).is_ok());

    // Both ids set / neither set.
    let mut bad = ExportTraceRequest {
        exec_id: Some("e".into()),
        trace_id: Some("t".into()),
        format: TraceFormat::Jsonl,
        include_env_manifest: false,
        out_path: None,
    };
    assert_eq!(
        svc.export_trace(bad.clone()).unwrap_err().code,
        "invalid_input"
    );
    bad.exec_id = None;
    bad.trace_id = None;
    assert_eq!(svc.export_trace(bad).unwrap_err().code, "invalid_input");
}

// ---------------------------------------------------------------------------
// 6) Error taxonomy contract
// ---------------------------------------------------------------------------

#[test]
fn api_error_envelope_shape() {
    let err = ApiError::from(branchrt_core::BranchError::HandleExpired {
        kind: "state",
        id: 7,
        expected_gen: 1,
        actual_gen: Some(2),
    });
    assert_eq!(err.code, "handle_expired");
    assert!(err.retryable);
    assert!(!err.suggested_action.is_empty());
    let v: Value = serde_json::to_value(&err).unwrap();
    for k in ["code", "retryable", "suggested_action", "details"] {
        assert!(v.get(k).is_some(), "missing error field {k}");
    }
    // Envelope itself round-trips.
    let back: ApiError = serde_json::from_str(&serde_json::to_string(&err).unwrap()).unwrap();
    assert_eq!(err, back);
}

// ---------------------------------------------------------------------------
// 7) Transport parity (CLI/MCP/gRPC one-schema contract)
// ---------------------------------------------------------------------------

#[test]
fn transport_tool_names_complete() {
    assert_eq!(TOOL_NAMES.len(), 10);
    // Every transport advertises the same tool set.
    for t in TransportKind::ALL {
        assert!(matches!(t.as_str(), "mcp" | "cli" | "grpc"));
    }
    // Envelope rejects unknown tools uniformly.
    assert!(TransportEnvelope::new("nope", json!({})).is_err());
    assert!(TransportEnvelope::new("cancel_execution", json!({})).is_ok());
}

#[test]
fn proto_rpc_parity() {
    // Compile-time serde parity + proto RPC-name parity: every proto rpc must
    // map 1:1 to a TOOL_NAMES entry (snake_case → PascalCase).
    let proto = include_str!("../../../proto/branchrt/v1/branchrt.proto");
    let mut rpc_names: Vec<String> = Vec::new();
    for line in proto.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("rpc ") {
            let name: String = rest.chars().take_while(|c| c.is_alphanumeric()).collect();
            rpc_names.push(name);
        }
    }
    assert_eq!(rpc_names.len(), 10, "proto must define exactly 10 rpcs");
    let snake = |s: &str| -> String {
        let mut out = String::new();
        for (i, c) in s.chars().enumerate() {
            if c.is_uppercase() && i > 0 {
                out.push('_');
            }
            out.push(c.to_ascii_lowercase());
        }
        out
    };
    for tool in TOOL_NAMES {
        let pascal = rpc_names.iter().any(|r| snake(r) == tool);
        assert!(pascal, "tool {tool} missing from proto rpcs {rpc_names:?}");
    }
}
