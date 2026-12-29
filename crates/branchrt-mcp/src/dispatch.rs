//! Transport dispatch, MCP tool catalog, and line-delimited JSON-RPC 2.0
//! handler for [`ExecutionService`].
//!
//! Routes untyped [`TransportEnvelope`] payloads to the 10 strongly-typed
//! [`ExecutionService`] methods so `#[serde(deny_unknown_fields)]` fails closed
//! with [`ApiError::invalid_input`] across MCP stdio, CLI, and gRPC seams.

use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{json, Value};

use crate::error::ApiError;
use crate::service::ExecutionService;
use crate::tools::{
    CancelExecutionRequest, CompareBackendsRequest, CreateStateRequest,
    DiscoverCapabilitiesRequest, EstimateResourcesRequest, ExecuteRolloutsRequest,
    ExportTraceRequest, ForkStateRequest, ProfileExecutionRequest, RankTrajectoriesRequest,
    TOOL_NAMES,
};
use crate::transport::TransportEnvelope;

/// MCP protocol version advertised by `initialize`.
const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// JSON-RPC 2.0 error code for malformed JSON.
const JSONRPC_PARSE_ERROR: i64 = -32700;
/// JSON-RPC 2.0 error code for invalid request envelope.
const JSONRPC_INVALID_REQUEST: i64 = -32600;
/// JSON-RPC 2.0 error code for unknown method.
const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
/// JSON-RPC 2.0 error code for invalid method parameters.
const JSONRPC_INVALID_PARAMS: i64 = -32602;

/// Deserializes `payload` into `Req`, runs `op`, and serializes `Resp` back to JSON.
fn call_typed<Req, Resp, F>(tool: &str, payload: Value, op: F) -> Result<Value, ApiError>
where
    Req: DeserializeOwned,
    Resp: Serialize,
    F: FnOnce(Req) -> Result<Resp, ApiError>,
{
    let req: Req = serde_json::from_value(payload)
        .map_err(|err| ApiError::invalid_input(format!("invalid payload for {tool}: {err}")))?;
    let resp = op(req)?;
    serde_json::to_value(resp).map_err(|err| {
        ApiError::invalid_input(format!("failed to serialize response for {tool}: {err}"))
    })
}

/// Dispatches an untyped [`TransportEnvelope`] to the matching typed
/// [`ExecutionService`] method.
///
/// Deserializes `env.payload` into the exact request struct for `env.tool` so
/// `#[serde(deny_unknown_fields)]` rejects unexpected keys as
/// [`ApiError::invalid_input`].
///
/// # Errors
/// Returns [`ApiError::invalid_input`] on unknown tool names or malformed
/// request payloads, or propagates any [`ApiError`] returned by `service`.
pub fn dispatch_envelope<S: ExecutionService>(
    service: &S,
    env: TransportEnvelope,
) -> Result<Value, ApiError> {
    let tool = env.tool.as_str();
    let payload = env.payload;
    match tool {
        "discover_capabilities" => {
            call_typed::<DiscoverCapabilitiesRequest, _, _>(tool, payload, |req| {
                service.discover_capabilities(req)
            })
        }
        "estimate_resources" => {
            call_typed::<EstimateResourcesRequest, _, _>(tool, payload, |req| {
                service.estimate_resources(req)
            })
        }
        "create_state" => {
            call_typed::<CreateStateRequest, _, _>(tool, payload, |req| service.create_state(req))
        }
        "fork_state" => {
            call_typed::<ForkStateRequest, _, _>(tool, payload, |req| service.fork_state(req))
        }
        "execute_rollouts" => call_typed::<ExecuteRolloutsRequest, _, _>(tool, payload, |req| {
            service.execute_rollouts(req)
        }),
        "rank_trajectories" => call_typed::<RankTrajectoriesRequest, _, _>(tool, payload, |req| {
            service.rank_trajectories(req)
        }),
        "profile_execution" => call_typed::<ProfileExecutionRequest, _, _>(tool, payload, |req| {
            service.profile_execution(req)
        }),
        "compare_backends" => call_typed::<CompareBackendsRequest, _, _>(tool, payload, |req| {
            service.compare_backends(req)
        }),
        "export_trace" => {
            call_typed::<ExportTraceRequest, _, _>(tool, payload, |req| service.export_trace(req))
        }
        "cancel_execution" => call_typed::<CancelExecutionRequest, _, _>(tool, payload, |req| {
            service.cancel_execution(req)
        }),
        other => Err(ApiError::invalid_input(format!(
            "unknown tool {other:?}; expected one of {TOOL_NAMES:?}"
        ))),
    }
}

/// Builds a single MCP tool catalog entry with JSON Schema `inputSchema`.
fn tool_entry(name: &str, description: &str, properties: Value, required: &[&str]) -> Value {
    json!({
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": false
        }
    })
}

/// Returns the MCP-compatible `tools` array for all 10 canonical [`TOOL_NAMES`].
#[must_use]
pub fn tool_catalog_json() -> Value {
    json!([
        tool_entry(
            "discover_capabilities",
            "List visible GPU devices, registered world-model adapters, kernels, and runtime limits.",
            json!({
                "device_filter": { "type": "string" },
                "include_kernels": { "type": "boolean" },
                "include_models": { "type": "boolean" }
            }),
            &[],
        ),
        tool_entry(
            "estimate_resources",
            "Dry-run resource and roofline planner returning memory breakdown and feasibility.",
            json!({
                "model_id": { "type": "string" },
                "state_id": { "type": "string" },
                "num_candidates": { "type": "integer", "minimum": 1 },
                "horizon": { "type": "integer", "minimum": 1 },
                "action_repeat": { "type": "integer", "minimum": 1 },
                "precision": {
                    "type": "string",
                    "enum": ["fp16_accum_fp32", "bf16_accum_fp32", "fp32", "fp64"]
                },
                "memory_policy": {
                    "type": "string",
                    "enum": ["zero_copy_slab", "full_clone", "prefix_replay_fallback"]
                },
                "chunk_size": { "type": "integer", "minimum": 1 }
            }),
            &["model_id", "num_candidates", "horizon", "action_repeat", "precision", "memory_policy"],
        ),
        tool_entry(
            "create_state",
            "Encode or register an immutable frozen world state in the arena.",
            json!({
                "model_id": { "type": "string" },
                "observation_ref": { "type": "string" },
                "latent_ref": { "type": "string" },
                "metadata": { "type": "object" },
                "transfer_policy": { "type": "object" },
                "ttl_s": { "type": "integer", "minimum": 0 },
                "idempotency_key": { "type": "string" }
            }),
            &["model_id"],
        ),
        tool_entry(
            "fork_state",
            "Fork a frozen parent state into branch handles using copy-on-write or fallback policy.",
            json!({
                "parent_state_id": { "type": "string" },
                "num_branches": { "type": "integer", "minimum": 1 },
                "memory_policy": {
                    "type": "string",
                    "enum": ["zero_copy_slab", "full_clone", "prefix_replay_fallback"]
                },
                "labels": { "type": "array", "items": { "type": "string" } },
                "idempotency_key": { "type": "string" }
            }),
            &["parent_state_id", "num_branches", "memory_policy"],
        ),
        tool_entry(
            "execute_rollouts",
            "Execute chunked candidate rollouts under hard VRAM, wall-time, and step budgets.",
            json!({
                "state_id": { "type": "string" },
                "branch_group_id": { "type": "string" },
                "action_spec_ref": { "type": "string" },
                "inline_actions": { "type": "array", "items": { "type": "number" } },
                "horizon": { "type": "integer", "minimum": 1 },
                "action_repeat": { "type": "integer", "minimum": 1 },
                "chunk_size": { "type": "integer", "minimum": 1 },
                "precision": {
                    "type": "string",
                    "enum": ["fp16_accum_fp32", "bf16_accum_fp32", "fp32", "fp64"]
                },
                "budget": {
                    "type": "object",
                    "properties": {
                        "max_vram_bytes": { "type": "integer", "minimum": 0 },
                        "max_wall_s": { "type": "integer", "minimum": 0 },
                        "max_step_calls": { "type": "integer", "minimum": 0 }
                    },
                    "required": ["max_vram_bytes", "max_wall_s", "max_step_calls"],
                    "additionalProperties": false
                },
                "transfer_policy": { "type": "object" },
                "seed": { "type": "integer", "minimum": 0 },
                "retention_policy": {
                    "type": "string",
                    "enum": ["final_only", "summary_stats", "full_trajectory"]
                },
                "pruning_policy": {},
                "async_mode": { "type": "boolean" }
            }),
            &["horizon", "action_repeat", "precision", "budget", "seed"],
        ),
        tool_entry(
            "rank_trajectories",
            "Deterministically rank rollout trajectories in FP32 with lowest-index tie breaking.",
            json!({
                "result_handle": { "type": "string" },
                "goal_ref": { "type": "string" },
                "objective": { "type": "string" },
                "uncertainty_penalty": { "type": "number" },
                "top_k": { "type": "integer", "minimum": 1 },
                "tie_break": { "type": "string", "enum": ["lowest_index"] },
                "return_actions": { "type": "boolean" },
                "return_scores": { "type": "boolean" }
            }),
            &["result_handle", "goal_ref", "objective", "top_k"],
        ),
        tool_entry(
            "profile_execution",
            "Collect host/device timing breakdown and memory peaks for an execution or target spec.",
            json!({
                "exec_id": { "type": "string" },
                "target_spec": {},
                "mode": {
                    "type": "string",
                    "enum": ["lightweight_nvtx", "cupti", "nsys_cmd", "ncu_cmd"]
                },
                "repeat_warmup": { "type": "integer", "minimum": 0 },
                "repeat_measure": { "type": "integer", "minimum": 1 }
            }),
            &["mode", "repeat_measure"],
        ),
        tool_entry(
            "compare_backends",
            "Run invariant-first numeric and determinism comparison across two backends.",
            json!({
                "workload_ref": { "type": "string" },
                "baseline_backend": { "type": "string" },
                "candidate_backend": { "type": "string" },
                "tolerance": {
                    "type": "object",
                    "properties": {
                        "max_abs_err": { "type": "number" },
                        "max_rel_err": { "type": "number" },
                        "require_top1_match": { "type": "boolean" },
                        "elite_k": { "type": "integer", "minimum": 1 }
                    },
                    "required": ["max_abs_err", "max_rel_err", "require_top1_match"],
                    "additionalProperties": false
                },
                "seed": { "type": "integer", "minimum": 0 },
                "device_id": { "type": "integer", "minimum": 0 }
            }),
            &["workload_ref", "baseline_backend", "candidate_backend", "tolerance", "seed"],
        ),
        tool_entry(
            "export_trace",
            "Export provenance-tagged trace artifacts strictly inside the configured trace root.",
            json!({
                "exec_id": { "type": "string" },
                "trace_id": { "type": "string" },
                "format": {
                    "type": "string",
                    "enum": ["jsonl", "chrome_trace", "parquet", "gatekeeper_json"]
                },
                "include_env_manifest": { "type": "boolean" },
                "out_path": { "type": "string" }
            }),
            &["format"],
        ),
        tool_entry(
            "cancel_execution",
            "Cooperatively cancel a live execution (idempotent across repeated calls).",
            json!({
                "exec_id": { "type": "string" },
                "mode": { "type": "string", "enum": ["graceful_chunk", "abort_stream"] },
                "release_state_handles": { "type": "boolean" }
            }),
            &["exec_id"],
        ),
    ])
}

/// Serializes a JSON-RPC 2.0 success response line.
fn jsonrpc_ok(id: Value, result: Value) -> String {
    serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    }))
    .unwrap_or_else(|_| "{\"jsonrpc\":\"2.0\",\"id\":null,\"result\":{}}".to_string())
}

/// Serializes a JSON-RPC 2.0 error response line.
fn jsonrpc_error(id: Value, code: i64, message: impl Into<String>) -> String {
    serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into(),
        },
    }))
    .unwrap_or_else(|_| {
        "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32603,\"message\":\"Internal error\"}}"
            .to_string()
    })
}

/// Handles MCP `tools/call` and wraps tool successes/failures in MCP `CallToolResult`.
fn handle_tools_call<S: ExecutionService>(
    service: &S,
    id: Value,
    params: Option<&Value>,
) -> String {
    let Some(params_obj) = params.and_then(Value::as_object) else {
        return jsonrpc_error(
            id,
            JSONRPC_INVALID_PARAMS,
            "Invalid params: expected params object with 'name'",
        );
    };

    let Some(name) = params_obj.get("name").and_then(Value::as_str) else {
        return jsonrpc_error(
            id,
            JSONRPC_INVALID_PARAMS,
            "Invalid params: missing string params.name",
        );
    };

    let arguments = match params_obj.get("arguments") {
        None | Some(Value::Null) => json!({}),
        Some(value) => value.clone(),
    };

    let outcome =
        TransportEnvelope::new(name, arguments).and_then(|env| dispatch_envelope(service, env));

    let call_result = match outcome {
        Ok(value) => {
            let text = serde_json::to_string(&value).unwrap_or_else(|_| "{}".to_string());
            json!({
                "content": [{ "type": "text", "text": text }],
                "isError": false,
            })
        }
        Err(api_err) => {
            let text = serde_json::to_string(&api_err)
                .unwrap_or_else(|_| "{\"code\":\"invalid_input\"}".to_string());
            json!({
                "content": [{ "type": "text", "text": text }],
                "isError": true,
            })
        }
    };

    jsonrpc_ok(id, call_result)
}

/// Handles a single line-delimited JSON-RPC 2.0 request for MCP stdio transport.
///
/// Returns `None` for blank lines, `"notifications/initialized"`, and any
/// notification without an `"id"` field. Returns `Some(json_line)` for
/// requests and malformed JSON (`-32700`).
#[must_use]
pub fn handle_jsonrpc_line<S: ExecutionService>(service: &S, line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }

    let req: Value = match serde_json::from_str(trimmed) {
        Ok(val) => val,
        Err(err) => {
            return Some(jsonrpc_error(
                Value::Null,
                JSONRPC_PARSE_ERROR,
                format!("Parse error: {err}"),
            ));
        }
    };

    let Some(obj) = req.as_object() else {
        return Some(jsonrpc_error(
            Value::Null,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: expected JSON object",
        ));
    };

    let id = obj.get("id").cloned();

    if let Some(version) = obj.get("jsonrpc") {
        if version != "2.0" {
            return id.map(|req_id| {
                jsonrpc_error(
                    req_id,
                    JSONRPC_INVALID_REQUEST,
                    "Invalid Request: jsonrpc must be \"2.0\"",
                )
            });
        }
    }

    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        return Some(jsonrpc_error(
            id.unwrap_or(Value::Null),
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: missing string method",
        ));
    };

    if method == "notifications/initialized" {
        return None;
    }

    // Per JSON-RPC 2.0, notifications (requests without "id") produce no reply.
    let req_id = id?;

    let reply = match method {
        "initialize" => jsonrpc_ok(
            req_id,
            json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {}
                },
                "serverInfo": {
                    "name": "branchrt-mcp",
                    "version": env!("CARGO_PKG_VERSION"),
                }
            }),
        ),
        "ping" => jsonrpc_ok(req_id, json!({})),
        "tools/list" => jsonrpc_ok(req_id, json!({ "tools": tool_catalog_json() })),
        "tools/call" => handle_tools_call(service, req_id, obj.get("params")),
        unknown => jsonrpc_error(
            req_id,
            JSONRPC_METHOD_NOT_FOUND,
            format!("Method not found: {unknown}"),
        ),
    };

    Some(reply)
}
