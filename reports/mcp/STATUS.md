# branchrt-mcp — Control-Plane Schema Slice — Status

**Date:** 2026-12-25 (Europe/London)
**Scope:** Disjoint slice — `crates/branchrt-mcp`, `proto/branchrt/v1`, `reports/mcp` only.
Schema/type skeletons + tests per Blueprint §4. **No** networked server, no GPU work.
Root `Cargo.toml`, other crates, kernels, and research repos untouched.

## Files created

| File | Purpose |
|---|---|
| `crates/branchrt-mcp/Cargo.toml` | Standalone package (empty `[workspace]` table so it builds without editing root `members`); deps: `branchrt-core` (path), `serde`, `serde_json`; features `cli` (default), `mcp`, `grpc` |
| `src/lib.rs` | Module root + public re-exports |
| `src/error.rs` | `ApiError { code, retryable, suggested_action, details }` envelope; `From<BranchError>` mapping all 11 core `ErrorCode`s + transport-level `invalid_input` |
| `src/wire.rs` | Shared wire enums (`Precision`, `MemoryPolicy`, `TransferPolicySpec`, `Retention`, `Budget`) with snake_case tags identical to `branchrt-core::as_str()` and const converters to core policy types |
| `src/tools.rs` | All **10 tools**: request/response structs for `discover_capabilities`, `estimate_resources`, `create_state`, `fork_state`, `execute_rollouts`, `rank_trajectories`, `profile_execution`, `compare_backends`, `export_trace`, `cancel_execution`; `deny_unknown_fields` on all requests; `Provenance`, `ExecStatus`, `CancelOutcome`, trace formats |
| `src/service.rs` | `ExecutionService` trait (10 methods); shared validators (exclusivity rules, non-zero fields); `validate_trace_out_path` rejecting `..`, `~`, absolute, `C:`/scheme, and `\` separators — portable traversal rejection |
| `src/transport.rs` | `TransportKind` (mcp/cli/grpc), `TransportEnvelope`, feature-flag probes — the single dispatch seam for all frontends |
| `src/mock.rs` | `MockExecutionService` — deterministic in-process backend with exec lifecycle table (supports real cancel semantics) |
| `tests/schema_tests.rs` | 10 integration tests (see below) |
| `proto/branchrt/v1/branchrt.proto` | `branchrt.v1.ExecutionService` — all 10 RPCs, field/enum names mirroring the JSON wire schema; compilation optional (`--features grpc`), no build dep added |

## Test evidence (executed on spark-1240, not locally)

Host: `spark-1240` (`~/projects/branchrt/crates/branchrt-mcp`, `CARGO_TARGET_DIR=~/projects/branchrt/target-mcp`).

```
cargo test → 10 passed; 0 failed
cargo check --all-features → Finished dev profile, zero warnings
```

Tests:
1. `serde_round_trip_all_tools` — round-trip + byte-stable re-serialization for all 20 request/response types.
2. `deterministic_json_field_names` — serialized field order matches struct order; wire enum tags are `snake_case` (`prefix_replay_fallback`, `allow_staged_copy`, `chrome_trace`, `abort_stream`, ...).
3. `unknown_fields_rejected` — `deny_unknown_fields` fails closed on stray keys.
4. `invalid_enum_tag_rejected` — unknown `precision` tag rejected; valid tags parse.
5. `service_validation_rejects_bad_requests` — exclusivity (`observation_ref`|`latent_ref`, `state_id`|`branch_group_id`, `action_spec_ref`|`inline_actions`), non-zero horizon, empty model id.
6. `cancellation_is_idempotent` — running → `cancelled` (bytes reclaimed); repeat → `already_done`; unknown → `not_found`. Never an error.
7. `export_trace_rejects_path_traversal` — rejects `../`, `../../etc/passwd`, `/abs`, `sub/../../`, `~/`, `C:/...`, `..\\`; accepts nested relative paths.
8. `api_error_envelope_shape` — envelope has exactly `code`/`retryable`/`suggested_action`/`details`; round-trips; `HandleExpired` → `retryable: true`.
9. `transport_tool_names_complete` — 10 tools, all 3 transports share the name set, envelope rejects unknown tools.
10. `proto_rpc_parity` — `include_str!`s the proto, parses `rpc` names, asserts 1:1 PascalCase↔snake_case mapping against `TOOL_NAMES`.

## Design decisions / trade-offs

- **Workspace member.** The historical standalone-slice note is obsolete: the root `Cargo.toml` now lists `crates/branchrt-mcp` in `members`; no crate-local `[workspace]` table exists.
- **Wire types are independent of core types.** Core types have no `serde` (zero-dep by design); the mcp layer owns serde-capable structs with `const` converters — keeps `branchrt-core` untouched.
- **Sync trait.** `ExecutionService` is a plain `Send + Sync` trait (no async runtime dep); async wrappers land with the real transports.
- **Proto is text-only.** No `tonic`/`prost` dep in this slice; parity is enforced textually by `proto_rpc_parity` + snake_case tag tests. `optional`/`repeated` map to `Option`/`Vec`; `metadata_json`/`details_json`/`target_spec_json` carry free-form JSON where the wire schema uses `serde_json::Value`.
- **Validation lives in `service.rs`, not in transports** — single place all three frontends share, so error behavior cannot diverge.

## Blockers

None. Crates.io access from Spark worked; `serde`/`serde_json` locked and compiled.

## Integration notes / next actions

- Workspace wiring is complete. The executable transport uses the existing tracked `src/bin/branchrt-mcp.rs` source, now registered as the `branchrt-mcp` binary target.
- v0.3 transport closure: stdio JSON-RPC MCP and the CLI consume the same `tools.rs` types. Networked HTTP/`tonic` codegen remains future integration scope, not a claim for this package cycle.
- gRPC codegen (`prost`) intentionally deferred — enable under `grpc` feature when networking is in scope.


## 2026-12-31 UTC Update — stdio MCP/CLI executable registered and verified

The original schema slice intentionally deferred executable transports. The existing tracked `src/bin/branchrt-mcp.rs` source has now been registered in `Cargo.toml` with `required-features = ["cli"]`; the source file is byte-identical to `HEAD`, so the actual gap was manifest registration rather than missing source. It provides default/`stdio` line-delimited JSON-RPC 2.0 MCP transport, `list-tools`, one-shot `call <tool> [json_payload]`, architecture/memory-budget/trace-root flags, and a scheduler-backed deterministic `MockAdapter` service for offline package validation.

Spark verification (`~/projects/branchrt`, `cargo test -p branchrt-mcp --offline`): **1 lib test + 5 dispatch/stdio tests + 7 scheduler-service tests + 10 schema tests passed; 0 failed**. Direct smoke evidence: `list-tools` emitted 10 tools; `call discover_capabilities {}` returned valid capability JSON; piped stdio initialize/tools-list returned server `branchrt-mcp 0.1.0` and 10 tools.

Closure decision: stdio MCP + CLI is the implementable package transport. Networked HTTP/gRPC servers are not claimed in this package cycle; the proto and transport schema remain integration contracts.
