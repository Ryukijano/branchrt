//! Integration tests for `dispatch_envelope`, `tool_catalog_json`,
//! `handle_jsonrpc_line`, and the `branchrt-mcp` stdio/CLI binary.

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};

use branchrt_core::{DeviceArch, MemoryLedgerConfig};
use branchrt_mcp::tools::{
    CancelOutcome, CompareBackendsResponse, CreateStateResponse, DiscoverCapabilitiesResponse,
    EstimateResourcesResponse, ExecStatus, ExecuteRolloutsResponse, ExportTraceResponse,
    ForkStateResponse, ProfileExecutionResponse, RankTrajectoriesResponse, TOOL_NAMES,
};
use branchrt_mcp::{
    dispatch_envelope, handle_jsonrpc_line, tool_catalog_json, ApiError, SchedulerExecutionService,
    TransportEnvelope,
};
use branchrt_sched::mock::MockAdapter;
use serde_json::{json, Value};

fn temp_trace_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "branchrt-mcp-dispatch-tests-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn test_service(tag: &str) -> (SchedulerExecutionService<MockAdapter>, PathBuf) {
    let trace_root = temp_trace_dir(tag);
    let adapter = MockAdapter::new(1024, 256);
    let ledger = MemoryLedgerConfig::new(DeviceArch::H200Sm90, 16 * 1024 * 1024, 0, None).unwrap();
    let svc = SchedulerExecutionService::new_synchronous(adapter, ledger, trace_root.clone());
    (svc, trace_root)
}

#[test]
fn dispatch_envelope_full_lifecycle_round_trip() {
    let (svc, trace_root) = test_service("lifecycle");

    // 1. discover_capabilities
    let caps_val = dispatch_envelope(
        &svc,
        TransportEnvelope::new(
            "discover_capabilities",
            json!({ "include_kernels": true, "include_models": true }),
        )
        .unwrap(),
    )
    .unwrap();
    let caps: DiscoverCapabilitiesResponse = serde_json::from_value(caps_val).unwrap();
    assert_eq!(caps.models[0].id, "mock-v0");

    // 2. estimate_resources
    let est_val = dispatch_envelope(
        &svc,
        TransportEnvelope::new(
            "estimate_resources",
            json!({
                "model_id": "mock-v0",
                "num_candidates": 4,
                "horizon": 3,
                "action_repeat": 1,
                "precision": "fp16_accum_fp32",
                "memory_policy": "zero_copy_slab"
            }),
        )
        .unwrap(),
    )
    .unwrap();
    let est: EstimateResourcesResponse = serde_json::from_value(est_val).unwrap();
    assert!(est.feasible);
    assert_eq!(est.est_step_calls, 12);

    // 3. create_state
    let st_val = dispatch_envelope(
        &svc,
        TransportEnvelope::new(
            "create_state",
            json!({
                "model_id": "mock-v0",
                "observation_ref": "obs://frame0",
                "metadata": { "embodiment": "mock_arm" }
            }),
        )
        .unwrap(),
    )
    .unwrap();
    let st: CreateStateResponse = serde_json::from_value(st_val).unwrap();
    assert!(st.frozen);

    // 4. fork_state
    let fork_val = dispatch_envelope(
        &svc,
        TransportEnvelope::new(
            "fork_state",
            json!({
                "parent_state_id": st.state_id,
                "num_branches": 4,
                "memory_policy": "zero_copy_slab"
            }),
        )
        .unwrap(),
    )
    .unwrap();
    let fork: ForkStateResponse = serde_json::from_value(fork_val).unwrap();
    assert_eq!(fork.branch_ids.len(), 4);

    // 5. execute_rollouts
    let exec_val = dispatch_envelope(
        &svc,
        TransportEnvelope::new(
            "execute_rollouts",
            json!({
                "branch_group_id": fork.branch_group_id,
                "action_spec_ref": "actions://plan0",
                "horizon": 3,
                "action_repeat": 1,
                "precision": "fp16_accum_fp32",
                "budget": {
                    "max_vram_bytes": 16 * 1024 * 1024,
                    "max_wall_s": 60,
                    "max_step_calls": 1000
                },
                "seed": 77
            }),
        )
        .unwrap(),
    )
    .unwrap();
    let exec: ExecuteRolloutsResponse = serde_json::from_value(exec_val).unwrap();
    assert_eq!(exec.status, ExecStatus::Completed);
    assert_eq!(exec.completed_candidates, 4);

    // 6. rank_trajectories
    let rank_val = dispatch_envelope(
        &svc,
        TransportEnvelope::new(
            "rank_trajectories",
            json!({
                "result_handle": exec.result_handle,
                "goal_ref": "goal://target",
                "objective": "mean_neg_l1",
                "top_k": 2,
                "return_actions": true,
                "return_scores": true
            }),
        )
        .unwrap(),
    )
    .unwrap();
    let ranked: RankTrajectoriesResponse = serde_json::from_value(rank_val).unwrap();
    assert_eq!(ranked.num_evaluated, 4);
    assert_eq!(ranked.ranked.len(), 2);

    // 6b. profile_execution
    let prof_val = dispatch_envelope(
        &svc,
        TransportEnvelope::new(
            "profile_execution",
            json!({
                "exec_id": exec.exec_id,
                "mode": "lightweight_nvtx",
                "repeat_warmup": 0,
                "repeat_measure": 1
            }),
        )
        .unwrap(),
    )
    .unwrap();
    let prof: ProfileExecutionResponse = serde_json::from_value(prof_val).unwrap();
    assert_eq!(prof.peak_alloc_bytes, exec.peak_bytes);

    // 6c. compare_backends (self-compare matching seed 77)
    let cmp_val = dispatch_envelope(
        &svc,
        TransportEnvelope::new(
            "compare_backends",
            json!({
                "workload_ref": "workload://dispatch",
                "baseline_backend": "mock-v0",
                "candidate_backend": "mock-v0",
                "tolerance": {
                    "max_abs_err": 1e-4,
                    "max_rel_err": 1e-4,
                    "require_top1_match": true,
                    "elite_k": 2
                },
                "seed": 77
            }),
        )
        .unwrap(),
    )
    .unwrap();
    let cmp: CompareBackendsResponse = serde_json::from_value(cmp_val).unwrap();
    assert!(cmp.passed);

    // 7. export_trace
    let trace_val = dispatch_envelope(
        &svc,
        TransportEnvelope::new(
            "export_trace",
            json!({
                "exec_id": exec.exec_id,
                "format": "gatekeeper_json",
                "include_env_manifest": true,
                "out_path": "runs/dispatch_roundtrip.json"
            }),
        )
        .unwrap(),
    )
    .unwrap();
    let exported: ExportTraceResponse = serde_json::from_value(trace_val).unwrap();
    assert!(exported.bytes > 0);
    assert!(trace_root.join("runs/dispatch_roundtrip.json").exists());

    // 8. cancel_execution (already completed -> AlreadyDone)
    let cancel_val = dispatch_envelope(
        &svc,
        TransportEnvelope::new(
            "cancel_execution",
            json!({
                "exec_id": exec.exec_id,
                "mode": "graceful_chunk"
            }),
        )
        .unwrap(),
    )
    .unwrap();
    let cancelled: branchrt_mcp::tools::CancelExecutionResponse =
        serde_json::from_value(cancel_val).unwrap();
    assert_eq!(cancelled.final_status, CancelOutcome::AlreadyDone);

    let _ = std::fs::remove_dir_all(&trace_root);
}

#[test]
fn dispatch_envelope_rejects_unknown_fields_as_invalid_input() {
    let (svc, trace_root) = test_service("unknown-fields");

    let env = TransportEnvelope::new(
        "discover_capabilities",
        json!({
            "include_models": true,
            "bogus_extra_field": 123
        }),
    )
    .unwrap();
    let err = dispatch_envelope(&svc, env).unwrap_err();
    assert_eq!(err.code, "invalid_input");
    assert!(!err.retryable);

    let _ = std::fs::remove_dir_all(&trace_root);
}

#[test]
fn dispatch_envelope_rejects_unknown_tool_name() {
    let (svc, trace_root) = test_service("unknown-tool");

    let env_err = TransportEnvelope::new("nonexistent_tool", json!({})).unwrap_err();
    assert_eq!(env_err.code, "invalid_input");

    let direct_err = dispatch_envelope(
        &svc,
        TransportEnvelope {
            tool: "nonexistent_tool".to_string(),
            payload: json!({}),
        },
    )
    .unwrap_err();
    assert_eq!(direct_err.code, "invalid_input");

    let _ = std::fs::remove_dir_all(&trace_root);
}

#[test]
fn handle_jsonrpc_line_covers_mcp_protocol_and_errors() {
    let (svc, trace_root) = test_service("jsonrpc");

    // initialize
    let init_line = handle_jsonrpc_line(
        &svc,
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"0.1"}}}"#,
    )
    .expect("initialize returns a response");
    let init_json: Value = serde_json::from_str(&init_line).unwrap();
    assert_eq!(init_json["id"], 1);
    assert_eq!(init_json["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(init_json["result"]["serverInfo"]["name"], "branchrt-mcp");
    assert_eq!(
        init_json["result"]["serverInfo"]["version"],
        env!("CARGO_PKG_VERSION")
    );
    assert_eq!(init_json["result"]["capabilities"], json!({ "tools": {} }));

    // notifications/initialized -> None
    assert!(handle_jsonrpc_line(
        &svc,
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#
    )
    .is_none());

    // Arbitrary notification without id -> None
    assert!(handle_jsonrpc_line(&svc, r#"{"jsonrpc":"2.0","method":"ping"}"#).is_none());

    // ping
    let ping_line = handle_jsonrpc_line(&svc, r#"{"jsonrpc":"2.0","id":"p-1","method":"ping"}"#)
        .expect("ping returns a response");
    let ping_json: Value = serde_json::from_str(&ping_line).unwrap();
    assert_eq!(ping_json["id"], "p-1");
    assert_eq!(ping_json["result"], json!({}));

    // tools/list -> exact 10 tools matching TOOL_NAMES
    let list_line = handle_jsonrpc_line(&svc, r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#)
        .expect("tools/list returns a response");
    let list_json: Value = serde_json::from_str(&list_line).unwrap();
    let tools = list_json["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 10);
    let listed_names: Vec<&str> = tools
        .iter()
        .map(|entry| entry["name"].as_str().unwrap())
        .collect();
    assert_eq!(listed_names.as_slice(), &TOOL_NAMES);
    assert_eq!(tools, tool_catalog_json().as_array().unwrap());
    for entry in tools {
        assert_eq!(entry["inputSchema"]["type"], "object");
    }

    // tools/call success
    let call_ok_line = handle_jsonrpc_line(
        &svc,
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"discover_capabilities","arguments":{"include_models":true}}}"#,
    )
    .expect("tools/call returns a response");
    let call_ok_json: Value = serde_json::from_str(&call_ok_line).unwrap();
    assert_eq!(call_ok_json["result"]["isError"], false);
    let text_ok = call_ok_json["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    let caps: DiscoverCapabilitiesResponse = serde_json::from_str(text_ok).unwrap();
    assert_eq!(caps.models[0].id, "mock-v0");

    // tools/call error (unknown field / ExecutionService error -> isError: true with ApiError JSON)
    let call_err_line = handle_jsonrpc_line(
        &svc,
        r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"fork_state","arguments":{"parent_state_id":"state-404","num_branches":2,"memory_policy":"zero_copy_slab"}}}"#,
    )
    .expect("tools/call error returns a response");
    let call_err_json: Value = serde_json::from_str(&call_err_line).unwrap();
    assert_eq!(call_err_json["result"]["isError"], true);
    let text_err = call_err_json["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    let api_err: ApiError = serde_json::from_str(text_err).unwrap();
    assert_eq!(api_err.code, "handle_expired");

    // Malformed JSON -> -32700 parse error
    let parse_err_line =
        handle_jsonrpc_line(&svc, "{not valid json").expect("parse error returns a response");
    let parse_err_json: Value = serde_json::from_str(&parse_err_line).unwrap();
    assert_eq!(parse_err_json["error"]["code"], -32700);

    // Unknown method -> -32601 method not found
    let method_err_line = handle_jsonrpc_line(
        &svc,
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/nonexistent"}"#,
    )
    .expect("unknown method returns a response");
    let method_err_json: Value = serde_json::from_str(&method_err_line).unwrap();
    assert_eq!(method_err_json["id"], 5);
    assert_eq!(method_err_json["error"]["code"], -32601);

    let _ = std::fs::remove_dir_all(&trace_root);
}

#[test]
fn subprocess_stdio_and_cli_smoke_test() {
    let bin = env!("CARGO_BIN_EXE_branchrt-mcp");
    let trace_root = temp_trace_dir("subprocess");

    // 1. Subprocess `call discover_capabilities '{}'`
    let call_out = Command::new(bin)
        .args([
            "--arch",
            "gb10_sm121",
            "--budget-bytes",
            "67108864",
            "--trace-root",
            trace_root.to_str().unwrap(),
            "call",
            "discover_capabilities",
            "{}",
        ])
        .output()
        .expect("spawn branchrt-mcp call");
    assert!(
        call_out.status.success(),
        "call failed: {}",
        String::from_utf8_lossy(&call_out.stderr)
    );
    let caps: DiscoverCapabilitiesResponse =
        serde_json::from_slice(&call_out.stdout).expect("valid JSON from CLI call");
    assert_eq!(caps.devices[0].arch, "gb10_sm121");
    assert_eq!(caps.devices[0].vram_bytes, 67_108_864);

    // 2. Subprocess `stdio` JSON-RPC session
    let mut child = Command::new(bin)
        .args(["stdio", "--trace-root", trace_root.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn branchrt-mcp stdio");

    {
        let mut stdin = child.stdin.take().unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{{}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","method":"notifications/initialized"}}"#
        )
        .unwrap();
        writeln!(stdin, r#"{{"jsonrpc":"2.0","id":2,"method":"ping"}}"#).unwrap();
        writeln!(stdin, r#"{{"jsonrpc":"2.0","id":3,"method":"tools/list"}}"#).unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{{"name":"discover_capabilities","arguments":{{"include_kernels":true}}}}}}"#
        )
        .unwrap();
        stdin.flush().unwrap();
    }

    let stdout = child.stdout.take().unwrap();
    let lines: Vec<String> = BufReader::new(stdout)
        .lines()
        .map(|l| l.expect("read stdout line"))
        .collect();
    let status = child.wait().expect("wait for stdio child");
    assert!(status.success(), "stdio exited with {status}");

    // notifications/initialized produces no line -> exactly 4 JSON-RPC responses.
    assert_eq!(lines.len(), 4);

    let r1: Value = serde_json::from_str(&lines[0]).unwrap();
    assert_eq!(r1["id"], 1);
    assert_eq!(r1["result"]["protocolVersion"], "2024-11-05");

    let r2: Value = serde_json::from_str(&lines[1]).unwrap();
    assert_eq!(r2["id"], 2);
    assert_eq!(r2["result"], json!({}));

    let r3: Value = serde_json::from_str(&lines[2]).unwrap();
    assert_eq!(r3["id"], 3);
    assert_eq!(r3["result"]["tools"].as_array().unwrap().len(), 10);

    let r4: Value = serde_json::from_str(&lines[3]).unwrap();
    assert_eq!(r4["id"], 4);
    assert_eq!(r4["result"]["isError"], false);
    let inner: DiscoverCapabilitiesResponse =
        serde_json::from_str(r4["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(inner.models[0].id, "mock-v0");

    // 3. Subprocess `list-tools` and `--help`
    let list_out = Command::new(bin)
        .arg("list-tools")
        .output()
        .expect("spawn branchrt-mcp list-tools");
    assert!(list_out.status.success());
    let listed: Vec<Value> = serde_json::from_slice(&list_out.stdout).unwrap();
    assert_eq!(listed.len(), 10);

    let help_out = Command::new(bin)
        .arg("--help")
        .output()
        .expect("spawn branchrt-mcp --help");
    assert!(help_out.status.success());
    assert!(String::from_utf8_lossy(&help_out.stdout).contains("USAGE:"));

    // 4. Subprocess `call` error exits non-zero with ApiError JSON on stderr
    let err_out = Command::new(bin)
        .args(["call", "discover_capabilities", r#"{"bogus":true}"#])
        .output()
        .expect("spawn branchrt-mcp call error");
    assert!(!err_out.status.success());
    let cli_err: ApiError = serde_json::from_slice(&err_out.stderr).unwrap();
    assert_eq!(cli_err.code, "invalid_input");

    let _ = std::fs::remove_dir_all(&trace_root);
}
