# branchrt-sched — Status Report

**Date:** 2026-12-25
**Scope:** v0.2 scheduler slice — chunk planner, execution engine, deterministic RNG, cancellation, FP32 ranking, typed ops, trace export.
**Edit boundary:** `crates/branchrt-sched/**` and `reports/sched/**` only. Root `Cargo.toml`, `branchrt-core`, other crates untouched.

## Files created

| File | Contents |
|---|---|
| `crates/branchrt-sched/Cargo.toml` | Standalone manifest; own `[workspace]` table (root workspace lists only `branchrt-core` and cannot be edited); sole dep `branchrt-core = { path = "../branchrt-core" }`. Zero external deps. |
| `src/lib.rs` | `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, module wiring + re-exports. |
| `src/rng.rs` | `candidate_seed(base_seed, step, candidate_index)` splitmix64-keyed hashing; `CandidateRng` per-index stream (Invariant N2 — chunk-order independent by construction). |
| `src/planner.rs` | `plan_chunks(adapter, ledger, shape)` → `ResourceEstimate` + `ChunkPlan`; dry-run admission against ledger headroom; `max_batch_hint` cap; typed `InsufficientMemoryBudget` with `suggested_chunk`. |
| `src/executor.rs` | `Engine<A: WorldModelAdapter>`: typed `estimate` / `execute` / `cancel_execution`; encode → fork_meta → per-chunk step_batch → per-chunk score_batch; H1–H3 enforcement on `StepMetrics`; `max_step_calls` budget; reservation → `PendingRelease` → reclaim via `ReclaimHook` (M4); `EventReadyNow` provided. |
| `src/cancel.rs` | `CancellationToken` (single AtomicU8 state: live/graceful/abort, first-cancel-wins) + `CancelMode::{GracefulChunk, AbortStep}`; sampled at chunk and step boundaries. |
| `src/rank.rs` | `rank_top_k` — total order `(score desc, candidate_index asc)`, NaN sorts last, `num_tied_at_cutoff` audit count (N3). |
| `src/trace.rs` | `TraceLog` over core `TraceEvent` + pluggable `Clock`; `LogicalClock` for byte-reproducible traces; JSONL export per exec (`export_trace` backend). |
| `src/mock.rs` | `MockAdapter` implementing the full core trait; configurable fixed/per-candidate bytes, host-copy/sync fault injection; RNG-folded deterministic scores. |
| `tests/deterministic.rs` | 13 integration tests (all CUDA-free). |

## Typed operations implemented (future MCP backends)

`estimate_resources` → `Engine::estimate`; `execute_rollouts` → `Engine::execute`; `cancel_execution` → `Engine::cancel_execution` + token; `rank_trajectories` → `rank_top_k`; `export_trace` → `TraceLog::to_jsonl_for`.

## Test results — DGX Spark (`spark-1240`, aarch64, rustc/cargo 1.95.0)

Command: `cd ~/projects/branchrt/crates/branchrt-sched && CARGO_TARGET_DIR=target-sched cargo test`

- `src/lib.rs` unittests: **15 passed, 0 failed**
- `tests/deterministic.rs`: **13 passed, 0 failed**
- Doc-tests: 0
- Compile warnings: none observed.
- Coverage: budget admission (auto-chunk vs hard reject + `suggested_chunk`), suggested chunk sizing incl. `max_batch_hint`, chunk-order invariance of seeds/scores/metas (chunk 64 vs 13 vs 1), lowest-index tie-break with cutoff-tie count, graceful + abort cancellation with full reclamation (`zero_leak`, occupied = 0), M4 pending-release accounting with `EventNeverReady`, DeviceOnly blocking both declared `host_sync_ops_per_step > 0` and runtime `host_copy_bytes > 0`, `AllowStagedCopy` permit path, `max_step_calls` `BudgetExceeded`, deterministic JSONL trace scoping.

## Design decisions / trade-offs

- **Not a workspace member.** Root `Cargo.toml` is out of scope, so the crate carries its own `[workspace]` table — compiles standalone anywhere via the path dep. When the root workspace eventually adds it, delete that table (or add `exclude`) — one-line change.
- **Reservation model:** one worst-case-chunk reservation per exec (v0.2 chunk slabs are reused across chunks). Per-slab reservations arrive with `branchrt-arena`; the release/reclaim path already iterates all reservations of the exec.
- **Cancel semantics:** cooperative cancel returns `Ok(ExecutionResult{status: Cancelled})` with partial scores preserved (per-index `Option`s) — mirrors `cancel_execution` tool contract rather than the `BranchError::Cancelled` hard-abort path.
- **ReclaimHook** abstracts `cudaEventQuery`; the ledger's M4 pending-release accounting is exercised by tests without CUDA.
- **Explicit `chunk_size` is clamped to the planned maximum** rather than rejected — matching the `suggested_chunk` recovery contract.
- `Engine::cancel_execution` is `&self` token-map lookup; meaningful once execution is driven from another thread/task — synchronous v0.2 callers use the token directly.

## Blockers

None. Dependency resolution needed no network (single path dep).

## Next actions

- Plug `ReclaimHook` into real CUDA events when `branchrt-arena` lands.
- Wire `ExecutionRequest`/`ExecutionResult` into `branchrt-mcp`'s `ExecutionService` (v0.3).
- Mirror remote `target-sched/` is build output only — not synced back.
