# branchrt-arena — Slice Status (2026-12-26)

## Scope

Disjoint slice: new crate `crates/branchrt-arena` only (plus this report).
No edits to root `Cargo.toml`, `branchrt-core`, kernels, or research repos.
The crate declares its own standalone `[workspace]` table so it builds with
`cargo test --manifest-path` without workspace membership; when the root
workspace later adds it as a member, drop that table and switch to
`workspace`-inherited package fields to match `branchrt-core`.

## Files

- `crates/branchrt-arena/Cargo.toml` — zero external deps; path dep on
  `branchrt-core`; `cuda` feature (stub backend only); `unsafe_code = forbid`.
- `src/lib.rs` — module map + re-exports.
- `src/handle.rs` — `HandleTable<T>` / `ArenaHandle` (slot + generation, ABA-safe, C1).
- `src/event.rs` — `EventBackend` trait + `MockEventBackend` (manual completion
  tokens standing in for `cudaEventQuery`), `all_complete` poll helper (C3/M4).
- `src/backend.rs` — `MemoryBackend` trait + `Buffer`; `CpuBackend` with
  per-domain outstanding-byte counters; `cuda`-gated `CudaBackend` stub that
  fails closed with `BackendUnavailable` (C4).
- `src/slab.rs` — `Slab` (role, `is_frozen`, `last_use` event list,
  `release_event`, ledger `reservation`, backend `Buffer`) + `SlabPool`
  (`begin_release` → `PendingRelease`; `reclaim` frees only after gate +
  all consumer events complete).
- `src/prefix.rs` — `PrefixHandle` (read-only views; `write` fails closed,
  C2) + `cow_clone_bytes`.
- `src/cow.rs` — `CowBlockTable` (`fork_shared` bumps refcounts with
  `copy_bytes == 0`; `needs_cow` on shared/frozen; `cow_rebind` enforces
  dtype invariance M3 and refuses rebind of already-private blocks;
  `release_ref` returns slab on last ref).
- `src/ring.rs` — `RingBuffer`: fixed capacity, in-place append, oldest-first
  eviction on wraparound, chronological iteration, monotonic `appended`.
- `src/staging.rs` — `PinnedStagingPool`: bounded, `TransferPolicy`-checked
  leases carrying their ledger `ReservationId` (H2, M1).
- `src/dlpack.rs` — `DlDeviceType` codes, `DlTensorSpec` with
  `validate_import` (device/dtype/alignment/explicit-contiguous-strides, D2)
  and `export_flags` → `DLPACK_FLAG_BITMASK_READ_ONLY` for prefix export (D3).
  `extern "C"` `DLManagedTensor`/deleter wiring (D1) deferred — `unsafe` is
  forbidden in this crate and the bridge belongs to `branchrt-py` anyway.
- `src/arena.rs` — `Arena<B,E>` façade: admission-before-alloc (M2),
  `freeze_prefix`, `cow_clone_slab`, `record_use`,
  `release_slab`/`reclaim_ready` two-phase event-gated release, staging
  lease/release through the ledger.
- `tests/arena_tests.rs` — 10 integration tests.

## Verification (DGX Spark `spark-1240-tailscale`, no local GPU/compile)

Host: `spark-1240`, `cargo 1.95.0` / `rustc 1.95.0`.
Command: `cd ~/projects/branchrt/crates/branchrt-arena &&
CARGO_TARGET_DIR=/tmp/brt-arena-target cargo test --offline`

- `cargo test --offline`: **10 passed / 0 failed** (0 deps fetched; only dep
  is `branchrt-core` via path).
- `cargo clippy --offline --all-targets`: **0 warnings**.
- `cargo check --offline --features cuda`: clean (stub backend compiles
  without CUDA toolchain).

Tests cover: generation/ABA + forged-generation + wrong-kind handle rejection;
frozen prefix denying mutation through both `PrefixHandle` and direct slab
access; CoW refcount share/rebind/last-ref release incl. dtype-mismatch and
double-rebind rejection; ring wraparound eviction order + size validation;
ledger admission fail-closed (1200 > 1024, `InsufficientMemoryBudget`,
`unified_memory=true` on GB10); staging `DeviceOnly` → `UnexpectedHostCopy`,
policy-cap rejection, bucket accounting to zero; event-ordered reclamation
(gate pending → no reclaim; use-event pending → no reclaim; then reclaim +
`assert_zero_leak`); double-release / reclaim-without-release errors;
DLPack device/id/dtype/alignment/stride mismatches + read-only export flag.

## Integration notes

- `Arena` is generic over `MemoryBackend` + `EventBackend`; a real CUDA
  backend implements the same two traits — no arena-logic changes needed.
- Release protocol: `record_use` during consumption → `release_slab(stream)`
  records a gate event and moves the reservation to `PendingRelease` →
  `reclaim_ready` frees buffer + `mark_reclaimed` once gate AND all
  `last_use` events complete. This is the C3/M4 handshake; on real CUDA the
  events are `cudaEvent_t` recorded on the consuming streams.
- Staging release is synchronous-by-design in this slice (host buffers aren't
  stream-gated) but still passes through the `PendingRelease`→`Reclaimed`
  ledger handshake.
- `Slab::last_use` uses `Vec<(StreamId, EventId)>` instead of `SmallVec` —
  zero-dep constraint of this slice; swap freely later.
- Not yet covered (deferred): `ExecId`-scoped bulk cancel draining all
  reservations, VA-range sub-allocation (`cuMemCreate`), real DLPack FFI.

## Blockers

None. No network fetches were required; everything ran `--offline` on Spark.
