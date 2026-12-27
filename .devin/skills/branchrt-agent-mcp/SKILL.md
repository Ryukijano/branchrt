---
name: branchrt-agent-mcp
description: Design and expose a GPU-native Rust execution runtime as a typed, budget-enforced agent-native service over MCP (Rust SDK), CLI, and Tonic gRPC with zero silent host copies, cooperative cancellation, and reproducible execution traces.
---

# BranchRT Agent-Native Execution Interface (MCP / CLI / gRPC)

Use this workflow when designing or building the typed control plane over a Rust GPU execution engine (such as BranchRT). Do **not** bolt a thin ad-hoc MCP wrapper onto Python scripts—share one typed `ExecutionService` across MCP, CLI, and gRPC.

## 1. Single Typed Service, Three Thin Transports

- **`ExecutionService` (Tokio core):** Owns request validation, `MemoryLedger` admission, cooperative cancellation tokens, execution state, and trace recording.
- **Feature-gated transports** (`--features mcp,cli,grpc`):
  - `mcp`: Rust MCP SDK (`stdio` / streamable HTTP) for coding and research agents.
  - `cli`: `clap` binary for local scripts and human debugging.
  - `grpc`: `Tonic` service generated from `proto/` for remote/distributed clients.
- Zero business logic duplicated inside transport handlers.

## 2. Core Tool Surface (10 Typed Operations)

| Tool | Purpose | Key Contract |
|---|---|---|
| `discover_capabilities` | Report GPU arch (`sm_121`/`sm_90`/`sm_89`), free VRAM/unified RAM, available kernels, fallback backends, and model adapters | Read-only, instant |
| `estimate_resources` | Predict 5-bucket byte usage (`weights`, `immutable_prefix`, `cow_mutable`, `transient_workspace`, `host_pinned_staging`) and suggested max chunk size | Pre-flight before execution |
| `create_state` | Register an initial root state in the arena and return `StateId` | Enforces dtype & residency invariants |
| `fork_state` | Create `K` copy-on-write branches sharing immutable prefix slabs | Zero silent full-clone or FP32 upcast |
| `execute_rollouts` | Run batched action-conditioned rollouts within an explicit `ExecBudget` (bytes, wall ms, max calls) | Fails closed on budget exceedance |
| `rank_trajectories` | Score/rank candidate rollouts with explicit objective, uncertainty penalty, and deterministic tie-breaking | Records exact tie-break mode |
| `profile_execution` | Return per-stage timings, kernel backend selected, and `host_sync_ops` count | Flags any hidden DtoH/HtoD sync |
| `compare_backends` | Run matched A/B check across backends (`cutile-rs`, `cuda-oxide`, CUDA C++, Triton, eager) on fixed inputs & seeds | Returns latency + max abs/rel error |
| `export_trace` | Emit reproducible JSON/NVTX trace manifest (versions, GPU, seed, ledger peak, timings) | Never includes secrets/tokens |
| `cancel_execution` | Cooperatively cancel an active `ExecId` and release arena bytes after reclamation event completion | Verifies zero-leak byte delta |

## 3. Hard Safety & Ownership Invariants

1. **Device-only default:** Default `TransferPolicy::DeviceOnly`. Any implicit `.cpu()` / pageable DtoH / HtoD inside hot ops fails closed with `UnexpectedHostCopy` unless caller opts into bounded pinned staging.
2. **Pre-flight admission:** Reject over-budget calls before CUDA allocation with `InsufficientMemoryBudget { required_bytes, available_bytes, suggested_chunk }`. Account for unified memory on GB10 (`sm_121`) as a single shared pool.
3. **Structured, recoverable errors:** Return typed error codes with actionable hints (`suggested_chunk`, `fallback_backend`, `active_exec_id`), never raw panics or untrusted stderr blobs.
4. **No hidden job submission:** Cluster Slurm submission, deletion, and credential/auth steps stay outside the execution service.
5. **Reclamation proof:** Account `ExecId` cleanup only after `cudaEventQuery == Success`; expose peak and post-drop byte deltas in tests.

## 4. Verification Gate Before Calling a Tool Done

- Schema validation + round-trip serialization tests for all 10 tools.
- Over-budget rejection test, cooperative cancellation mid-rollout test, and post-drop zero-leak ledger test.
- Parity test confirming identical typed outputs across MCP, CLI, and gRPC for a fixed seed.
