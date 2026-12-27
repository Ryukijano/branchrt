# BranchRT Architecture & Phase-Gate Blueprint

**Status:** Draft v0.1 (design spec only — zero runtime code written; existing project repos strictly read-only)  
**Owner:** BranchRT Runtime & Agent API  
**Last updated:** 2026-12-25 (Europe/London)  
**Companion docs (pending):** `work/gate0_bottleneck_spec.md` (BranchRT Profiler & Gatekeeper), `work/v01_kernel_shortlist.md` (BranchRT Kernels)

> **Core rule:** Every runtime crate and optimization must cite a verified Gate-0 hotspot measured on real workloads after eliminating trivial host/Python mistakes. If residual execution is dominated by dense forward compute (flash-attn / GEMMs) rather than state management, BranchRT stays a thin kernel + dispatch layer instead of building speculative arena/scheduler complexity.

---

## 0. Verified Evidence Baseline (Read-Only Repo Audit)

All numbers below come directly from existing project artifacts (no new GPU jobs launched):

| Workload | Source | Key Measured Facts | Architectural Implication |
|---|---|---|---|
| **RoboJEPA 22M** (`cooldown_22m_150k`, GH200 95 GB, `1024` cands, `cem=15`, `rollout=5`, `repeat=2`, fp16) | `D:\Projects\world_models_interpra\isambard\rankability\results\t0_speed\README.md` | Baseline `227.3 / 165.5 / 215.9 s` (`cem_s`). `features.cpu()` pageable DtoH = **87.3 s (75.2%)** (~255 MB/copy at `B=128`, ~4.8 GB/s, ~1590 copies). `chunk=512` + `keep_gpu` → `69.4 / 51.2 / 30.4 / 13.8 s` (**3.2–3.3×** in-env; standalone median `264.3 → 106.5 s`, **2.5×**); residual **~272 ms/call at `B=512`**. `B=1024` OOMs (`92.75/95 GB`, attn `torch.cat`). `torch.compile` **negative** (`reduce-overhead` ring-buffer overwrite / cloning OOM ~95 GB; `max-autotune-no-cudagraphs` `110–118 s` vs `96–106 s`). Kill test (≥4×) = **KILL**. | Forbid silent DtoH on hot paths; chunk-cap before launching; do **not** bet v0.1 on CUDA Graphs / `torch.compile`. Post-fix residual at 22M is compute-bound unless `nsys`/`ncu` proves kernel launch or concat/alloc waste remains. |
| **RoboJEPA 1B** (`cooldown_1b_150k`, GH200 95 GB, `samples=64 × 16`, `expandable_segments`) | `results\t0_memory\README.md` + `killtest_1b_64x16.json` | Predictor fp32 `3.79 GB`, encoder fp32 (CPU-offloaded) `6.87 GB`, `wm_state`+goal `~0.5 GB`, **KV cache `0.367 GB`/candidate** (fp16, 40L, 4 kv-heads, 8-frame, 602 tok, 128-dim) → `repeat(128)` = `47.0 GB` steady (`52.4 GB` total). Cache-fill (~step 3) triggers **+1× KV transient copy** → `B=128` OOM (`81.6 GB` alloc / `92.5 GB` resv; ~11 GB fragmentation without `expandable_segments`). `B=64` passes `<60 GB`: peak `54.33 GB` alloc / `55.62 GB` resv, post-call `4.84 GB`, `~1643–1647 s`/call (`2400` calls × `0.686 s`). Fixed-1024 invariance (20 states): **0/20 top-1 flips**, `max|Δscore| ≤ 8.9e-8` (22M) and `≤ 1.2e-7` (1B), `20/20` elite-20 overlap. | **Primary arena target:** eliminate eager `k.repeat()`/`v.repeat()` prefix duplication and the `+1×` cache-fill transient copy via immutable prefix slabs + ring/paged KV indexing — *if* Gate-0 confirms KV traffic/memory cap blocks target batch sizes. |
| **RoboJEPA state code** | `work\t0_speed\world_model_instr.py` | (1) `compute_new_pose` (L83–175) is `@torch.compiler.disable` and runs `.float().cpu().numpy()` + `scipy.spatial.transform.Rotation` loop + `torch.from_numpy(...).to(device)` per step. (2) `WorldModelState.repeat` (L274–330) force-casts `self.features.repeat(...).float()` and eagerly clones every layer's KV tensor. (3) `step()` asserts `t == 1` and single embodiment per batch. | Immediate zero-runtime-overhead kernel target: GPU-side batched SE(3) pose integration (eliminates hidden DtoH/HtoD + sync break). Never let `repeat()` force FP32 upcast. |
| **LeWorldModel PushT** | `isambard\lewm\src\le-wm\jepa.py` + `runs\pusht_baseline\pusht_baseline_summary.json` | Stateless sliding-window latent JEPA (`history_size=3`, no KV cache). `rollout()` calls `expand().clone()` then `torch.cat` on `emb` and `act` every step; `criterion()` = last-step MSE sum. Baseline `pusht/lewm`: **48/50 (96.0%)** in `113.66 s` (`random`: `0/50` in `7.0 s`, `goal_offset=25`, `eval_budget=50`, `seed=42`). | Validates adapter works cleanly **without** KV-cache assumptions; ring-buffer history views replace repeated `torch.cat`. |
| **GeoSurg-WAM** | `D:\Projects\geosurg_miccai2027\spec_code\geosurg_spec_v0.2\geosurg_spec\gates.yaml` + `wam\VERIFICATION_LEDGER_2026-11-29.md` | No turnkey deformable snapshot API exists in Orbit-Surgical / SurRoL (Bullet + Taichi MPM) / SOFA. Requires persistent geometric belief over hidden tissue/contact state, rigid instrument kinematics + deformable pos/vel + contact constraints + solver warm-start + RNG + obs buffers. Core metric: counterfactual contrast `ΔX*(A,B) = X*(s,B) - X*(s,A)` gated on A/A repeatability (`C0`/`G0`), with `deterministic reset + prefix replay` fallback. Uncertainty via `E-AURC` / coverage error. | Adapter must declare `SnapshotMode` explicitly (`ZeroCopySlab` / `FullClone` / `PrefixReplayFallback`) and carry opaque solver/belief/RNG state descriptors + uncertainty outputs. |

**Observed local dev host note:** `rustc`, `cargo`, `nvcc` (CUDA Toolkit `v13.4`), and `python` `3.13` are installed on Windows; standalone Rust CUDA kernel builds require pinned `rust-toolchain.toml` and CUDA 13+ per `cuda-rust-hf-kernels`. Verify exact versions on GB10 (`sm_121`, ARM64), H200 (`sm_90`, x86-64), and L40S (`sm_89`, x86-64) before locking builds.

---

## 1. Minimal Multi-Crate Cargo Workspace

Keep the workspace strictly at **6 crates** with a strict acyclic dependency graph. Standalone HF kernels live in a separate publishable crate/repo path (or `branchrt-kernels` with **zero** dependency on arena/scheduler/MCP) so users can `get_kernel(...)` without pulling the runtime.

```text
branchrt/
├── Cargo.toml                  # workspace resolver = "2", pinned deps & lints
├── rust-toolchain.toml         # pinned stable (>=1.89 for cutile-rs) + optional cuda-oxide channel note
├── crates/
│   ├── branchrt-core/          # zero CUDA/PyO3 deps: IDs, dtypes, shapes, errors, budgets, adapter traits, trace schema
│   ├── branchrt-kernels/       # standalone ops: cutile-rs (default) / cuda-oxide / CUDA C++ & Triton ABI shims + DLPack/tvm-ffi
│   ├── branchrt-arena/         # GPU memory ledger, immutable prefix slabs, CoW block table, ring buffers, pinned staging
│   ├── branchrt-sched/         # chunked rollout planner, continuous batching (gated), GPU pruning/compaction hooks, cancellation
│   ├── branchrt-py/            # PyO3 + Maturin bindings (cdylib, abi3), DLPack/tvm-ffi bridge, GIL-free execution wrappers
│   └── branchrt-mcp/           # ExecutionService + typed MCP (Rust SDK stdio/HTTP), CLI, and Tonic gRPC frontends (feature-gated)
├── proto/branchrt/v1/          # gRPC service definitions (compiled only with `--features grpc`)
└── benches/                    # reproducible benchmark harnesses emitting JSON matching Gatekeeper schema
```

### Dependency DAG (Strictly Acyclic)

```text
branchrt-core
  ├── branchrt-kernels        (no arena, sched, py, or mcp deps — standalone HF-publishable boundary)
  ├── branchrt-arena          (depends on: core; optional: kernels for gather/scatter/compact)
  └── branchrt-sched          (depends on: core, arena, kernels)
        ├── branchrt-py       (depends on: core, arena, sched, kernels)
        └── branchrt-mcp      (depends on: core, arena, sched; features: ["mcp", "cli", "grpc"])
```

| Crate | Owns | Explicit Non-Goals | Phase Gate |
|---|---|---|---|
| `branchrt-core` | Strongly typed IDs (`StateId`, `SlabId`, `BranchId`, `ExecId`), `DType`, `Device`, `MemoryBudget`, `Error`, `WorldModelAdapter` trait, `CapabilityManifest`, `TraceEvent` | No CUDA driver calls, no `tokio`, no Python, no allocators | v0.1 (minimal types) |
| `branchrt-kernels` | Pure, stateless GPU ops (e.g., fused SE(3) pose step, trajectory reduction, masked compaction / segmented top-k — **only** those selected by Gate-0 + Kernels shortlist) with `cutile-rs` → `cuda-oxide` → CUDA C++/Triton fallback dispatch + arch table (`sm_121`, `sm_90`, `sm_89`) | No state arena, no session lifetime, no MCP | **v0.1** (HF Hub standalone via `hf-kernel-builder` + `tvm-ffi`) |
| `branchrt-arena` | Hard-capped `MemoryLedger`, immutable `PrefixHandle`, CoW refcounted slab pool, fixed-capacity ring buffers (for LeWM/KV roll), explicit opt-in pinned host staging, event-ordered reclamation | No planning heuristics, no model-specific math | **v0.2** (gated on KV/concat bottleneck evidence) |
| `branchrt-sched` | Chunk-size auto-planner (`B_max` from ledger incl. transient headroom), rollout execution loop, cancellation tokens, optional GPU-side pruning/compaction and continuous batching (only if multi-request / adaptive branching is justified) | No direct `PyO3` or network I/O | **v0.2** (chunked executor) → **v0.3** (adaptive/batching) |
| `branchrt-py` | Thin `PyO3` + `Maturin` (`abi3`) wrapper exposing `Engine`, `ModelHandle`, `StateHandle`, `RolloutResult`, zero-copy DLPack import/export, Python adapter shim for research PyTorch models | No duplicated scheduling logic in Python | **v0.2** (minimal Python test harness) → **v0.3** |
| `branchrt-mcp` | Single typed `ExecutionService` (Tokio) backing three thin transports via Cargo features: `mcp` (Rust MCP SDK), `cli` (clap), `grpc` (Tonic). Resource estimator, budget enforcement, trace exporter, cooperative cancellation | No business logic split per transport; no Slurm submission (owned by Cluster Hygiene) | **v0.3** (MCP/CLI/gRPC over v0.2 runtime) |

**Boundary rule:** Existing Python research repos (`world_models_interpra`, `geosurg_miccai2027`) remain untouched and read-only; integration happens strictly via adapter shims in BranchRT consuming their checkpoints/interfaces.

---

## 2. Ownership & Safety Invariants (Rust ↔ CUDA ↔ DLPack / `tvm-ffi`)

Every cross-boundary transition must satisfy all invariants below; violations fail closed with a typed error (never silent fallback).

### 2.1 Zero Silent Host Copies
- **Invariant H1:** No implicit `DtoH`, `HtoD`, `.cpu()`, `.numpy()`, or pageable pinned-to-pageable transfer may occur inside `fork_state`, `execute_rollouts`, or `rank_trajectories`.
- **Invariant H2:** Host transfers require an explicit `TransferPolicy::AllowStagedCopy { max_bytes }` passed by the caller and backed by pre-allocated page-locked (`cuMemAllocHost`) staging buffers accounted in `MemoryLedger`. Default is `TransferPolicy::DeviceOnly`; attempting a host sync on a `DeviceOnly` execution returns `Error::UnexpectedHostCopy { op, bytes }`.
- **Invariant H3:** State updates that historically hopped to CPU (e.g., RoboJEPA `compute_new_pose` calling `scipy.Rotation`) must run on-device or be flagged as `host_sync_ops > 0` in `CapabilityManifest` and `profile_execution`.

### 2.2 Pinned Memory Budget Accounting
- **Invariant M1 (Pre-flight admission):** `MemoryLedger` tracks exact byte reservations across **five separate buckets** before any allocation executes:
  1. `weights_bytes` (model + encoder if resident)
  2. `immutable_prefix_bytes` (shared read-only root state / prefix KV slabs)
  3. `cow_mutable_bytes` (per-branch divergent KV/history slabs + ring buffers)
  4. `transient_workspace_bytes` (attention `cat`/scratch, **explicitly modeling cache-fill `+1× KV` spike** seen in `t0_memory` until ring indexing removes it)
  5. `host_pinned_staging_bytes` (bounded pinned CPU pool; separate from VRAM, unified-memory-aware on GB10 where host + device share physical DRAM)
- **Invariant M2 (Hard ceiling + reserve):** Admission requires `sum(active + requested) <= budget_bytes - safety_margin_bytes`. OOM is prevented at admission time (`Error::InsufficientMemoryBudget { required_bytes, available_bytes, suggested_chunk }`) rather than mid-rollout CUDA OOM. On GB10 (`sm_121` unified memory), `budget_bytes` caps total DRAM footprint including host-pinned staging.
- **Invariant M3 (Zero hidden upcasts):** `branchrt-arena` never changes tensor dtype on `fork`/`repeat` (prevents `features.repeat(...).float()` 2× bloat). Any dtype conversion must be explicitly requested and accounted in `MemoryLedger`.
- **Invariant M4 (Leak accounting):** On `ExecId` drop or cancellation, ledger bytes return to `0` delta only **after** the reclamation CUDA event completes (`cudaEventQuery == Success`), matching `t0_memory`'s `4.84 GB → 4.84 GB` post-call zero-leak bar.

### 2.3 Rust ↔ CUDA Stream & Lifetime Safety
- **Invariant C1 (Typed handles with generation):** External callers never receive raw `CUdeviceptr`. Handles are `(SlotId, generation: u64)` indexing an internal slab table; stale or freed handles return `Error::HandleExpired`.
- **Invariant C2 (Immutable prefix enforcement):** `PrefixHandle` exposes only shared read views (`&TensorView`, `DLPackConst`). Rust's borrow rules + slab `is_frozen: bool` flag prevent yielding `&mut` or writable buffers over a shared prefix; mutation forces CoW allocation into a private slab first.
- **Invariant C3 (Stream-ordered deallocation):** Every slab stores `last_use: SmallVec<[(StreamId, EventHandle); 2]>`. A slab may return to the free list **only** after all recorded consumer events complete (either deferred poll or `cudaStreamWaitEvent` when re-issued on the same stream). Zero `Drop`-time `cudaFree` while kernels may be in flight.
- **Invariant C4 (Explicit allocator ownership):** Arena slabs are sub-allocated from fixed pools / `cuMemCreate` virtual-address ranges (mirroring `expandable_segments` semantics without relying on PyTorch's caching allocator internals for Rust-owned slabs). PyTorch-owned allocations passed in via DLPack remain freed exclusively by their original PyTorch deleter.

### 2.4 DLPack / `tvm-ffi` / PyO3 ABI Invariants
- **Invariant D1 (Refcounted ownership via deleter):** Exported `DLManagedTensor` / `DLManagedTensorVersioned` sets `manager_ctx` to a heap-boxed `Arc<SlabLease>` (incrementing slab refcount + capturing device/stream lease). The deleter runs **idempotently** once (`Option::take`), validates no panic escapes `extern "C"`, and queues stream-ordered release rather than blocking the caller.
- **Invariant D2 (Zero implicit copy on import):** Imported DLPack/`tvm-ffi` tensors must pass checks for: matching `device_type` + `device_id`, supported `dtype`, alignment (`>= dtype.align`, 16-byte/128-byte kernel requirement), and explicit stride layout. Unsupported non-contiguous layouts return `Error::ShapeOrStrideMismatch` — never silent `.contiguous()`.
- **Invariant D3 (Read-only flag propagation):** Exporting a shared immutable prefix sets `DLPACK_FLAG_BITMASK_READ_ONLY` (in `DLManagedTensorVersioned`); consumers requesting mutable access must clone/CoW explicitly.
- **Invariant D4 (GIL separation):** `branchrt-py` releases the Python GIL (`py.allow_threads(...)`) before any CUDA kernel launch, arena wait, stream sync, or Tokio call. Python callbacks (for transitional PyTorch model adapters in v0.2/v0.3) re-acquire the GIL strictly inside the adapter boundary and return immediately without holding slab mutexes (prevents lock-inversion deadlocks).
- **Invariant D5 (Standalone ABI stability):** `branchrt-kernels` exposes `tvm-ffi` + DLPack entrypoints packaged with `hf-kernel-builder` (Python `abi3`), keeping zero dependency on PyTorch C++ ABI (`libtorch`) inside standalone kernels.

### 2.5 Numerical & Determinism Invariants
- **Invariant N1:** Reductions and trajectory scoring (L1, MSE, discounted return, uncertainty aggregation) accumulate in **FP32** even when latent/KV storage is FP16/BF16 (matching `t0_speed` / `t0_memory` contract).
- **Invariant N2:** Candidate RNG generation is keyed by `(base_seed, state_step, candidate_index)` rather than chunk loop order, guaranteeing chunk-size invariance (`B=512` vs `B=64` vs `B=32`).
- **Invariant N3:** Elite selection / top-k documents deterministic tie-breaking (lowest `candidate_index` wins on exact score ties) to eliminate the 2/20 tied-score flips observed in `t0_speed`.

---

## 3. Minimal Model-Adapter Trait

One compact trait in `branchrt-core` covers **stateful KV-cache models (RoboJEPA)**, **stateless sliding-window latent models (LeWorldModel PushT)**, and **spatial/contact counterfactual planners (GeoSurg-style)** — without forcing every model to fake a KV cache or differentiable physics.

```rust
/// Static description of what a model adapter supports and needs.
pub struct AdapterCapabilities {
    pub state_kind: StateKind,         // KvCachePaged | SlidingWindow | BeliefAndPhysics
    pub snapshot_mode: SnapshotMode,   // ZeroCopySlab | FullClone | PrefixReplayFallback
    pub supports_prefix_share: bool,
    pub supports_cuda_graph: bool,     // false for RoboJEPA eager until host ops removed
    pub supports_uncertainty: bool,    // true when step/score outputs calibrated U_i
    pub max_batch_hint: Option<usize>,
    pub host_sync_ops_per_step: u32,   // must be 0 to pass strict DeviceOnly mode
    pub dtypes: &'static [DType],
    pub action_spec: ActionSpec,       // dim, layout/embodiment tag, bounds, dt
    pub latent_layout: TensorSpec,     // e.g. [V, H, W, C] or [D] or node/contact buffers
}

pub enum SnapshotMode {
    /// Immutable shared slab + CoW deltas (e.g., RoboJEPA KV prefix, LeWM window view).
    ZeroCopySlab,
    /// Explicit deep copy of mutable state tensors/fields.
    FullClone,
    /// No trustworthy mid-episode snapshot API (e.g., unverified deformable sim);
    /// restore replays recorded action prefix: s_t = T^t(s_0, a_{0:t-1}).
    PrefixReplayFallback,
}

/// Core memory/compute contract — minimal surface implemented per model family.
pub trait WorldModelAdapter: Send + Sync {
    type StateMeta: Clone + Send + Sync;   // lightweight CPU descriptor (positions, embodiment, rng_key, solver_epoch)

    fn id(&self) -> &ModelId;
    fn capabilities(&self) -> &AdapterCapabilities;

    /// Exact byte breakdown for pre-flight MemoryLedger admission (no allocation).
    fn estimate_footprint(&self, req: &RolloutShape) -> FootprintEstimate;

    /// Encode raw observation into an initial immutable root state inside `arena`.
    /// Optional: models receiving pre-encoded latents or sim snapshots may bypass.
    fn encode(
        &self,
        obs: &TensorMap,
        arena: &mut ArenaTx<'_>,
        stream: StreamHandle,
    ) -> Result<(StateLayoutHandle, Self::StateMeta), BranchError>;

    /// Validate/prepare a branch fork from `parent` for `n_branches` without silent copies.
    /// For SnapshotMode::PrefixReplayFallback, records parent anchor + prefix length.
    fn fork_meta(
        &self,
        parent: &Self::StateMeta,
        n_branches: usize,
    ) -> Result<Vec<Self::StateMeta>, BranchError>;

    /// Advance one batch chunk by one step (or action_repeat sub-steps).
    /// Reads shared prefix slices read-only; writes only into `scratch_and_out` slabs.
    fn step_batch(
        &self,
        state_in: &BatchStateView<'_, Self::StateMeta>,
        actions: &TensorView<'_>,          // [B_chunk, action_dim] on device
        out: &mut BatchStateOut<'_, Self::StateMeta>,
        ctx: &StepContext,                 // stream, precision policy, cancel token, nvtx scope
    ) -> Result<StepMetrics, BranchError>;

    /// Optional goal/objective scoring fused over predicted state(s) -> FP32 [B_chunk] (+ optional U_i).
    /// Default implementation delegates to branchrt-kernels trajectory reduction.
    fn score_batch(
        &self,
        pred: &BatchStateView<'_, Self::StateMeta>,
        goal: &GoalSpec,
        objective: &ObjectiveSpec,
        stream: StreamHandle,
    ) -> Result<ScoreOutput, BranchError>;
}
```

### How the Three Target Workloads Map Cleanly

| Dimension | **RoboJEPA** (`22M` / `1B`) | **LeWorldModel PushT** (`le-wm`) | **GeoSurg-style Contact / Spatial Planner** |
|---|---|---|---|
| `StateKind` | `KvCachePaged` (KV cache `40L × 4H × 8F × 602 × 128` fp16 on 1B + `features [B,T,V,H,W,C]`, `states`, `camera_extrinsics`, `view_map`, `dt`, `embodiment_ids`) | `SlidingWindow` (`emb [B, history_size=3, D]`, `act [B, history_size, A]`; no KV cache) | `BeliefAndPhysics` (persistent geometric belief over hidden tissue/contact + rigid `SE(3)`/URDF kinematics + deformable nodal pos/vel + contact/solver warm-start + RNG + obs buffers) |
| `SnapshotMode` | `ZeroCopySlab` (immutable prefix KV + ring-indexed roll to avoid `+1×` transient copy) | `ZeroCopySlab` (ring/strided history view; removes per-step `torch.cat`) | `FullClone` (when engine passes Gate C0/G0) or **`PrefixReplayFallback`** (when snapshot fails audit, e.g., unverified Taichi MPM / SOFA) |
| `ActionSpec` | 7-D DROID `[dx,dy,dz,dr,dp,dyaw,dgrip]` or embodiment-mapped (e.g., `franka_omron`, `state_delta`); **all elements in a chunk share one embodiment** | Continuous PushT 2-D action (`action_dim`), standardized per dataset stats | Surgical instrument delta/target poses + jaw articulation; explicit bridge round-trip tolerance & control period |
| Key hotspot avoided | DtoH `features.cpu()` (75.2%), `compute_new_pose` CPU scipy loop, `repeat().float()` cast, eager KV `repeat()` | `expand().clone()` + repeated `torch.cat` allocations every rollout step | Non-repeatable forked state; naive CPU-side geometric reprojection / SE(3) transforms |
| `ScoreOutput` | Per-view weighted negative mean-L1 (`rewards [B, V]`, FP32 accum) against goal or sub-goal dict | Last-step negative MSE sum (`[B]`, FP32 accum) vs `goal_emb` | Counterfactual contrast `ΔX^(A,B) = F(b,B) - F(b,A)` and/or return − `λ·U_i` with calibrated uncertainty (`E-AURC`, coverage) |
| `supports_cuda_graph` | `false` (until `compute_new_pose` + dynamic cache-roll host ops eliminated) | `true` candidate (fixed-shape window) | `false` initially (depends on simulator backend) |

**Scope guard:** Multi-embodiment mixing within a single batch chunk is explicitly rejected (`Error::IncompatibleEmbodiment`) at admission time, matching RoboJEPA's current predictor contract.

---

## 4. Typed Agent-Native Control Plane (`branchrt-mcp` / CLI / gRPC)

All three transports (`MCP` via Rust SDK over stdio/Streamable HTTP, `CLI`, and `Tonic gRPC`) delegate to **one** strongly typed `ExecutionService` trait in `branchrt-mcp`. No shell-outs, no untyped stringly JSON blobs, no silent auto-scaling past caller budgets.

### 4.1 The 10 Typed MCP Tools

| Tool | Inputs (typed key fields) | Outputs (typed key fields) | Effect / Idempotency | Budget & Error Contract |
|---|---|---|---|---|
| `discover_capabilities` | `{ device_filter?, include_kernels?, include_models? }` | `{ devices: [{id, arch, sm, vram_bytes, unified_mem, nominal_bw_gbs}], models: [AdapterCapabilities], kernels: [{name, track, archs, version, fallback}], limits: {max_concurrent_execs, allow_host_copy} }` | Read-only / idempotent | Fast metadata call; never allocates GPU memory or triggers model load. |
| `estimate_resources` | `{ model_id, state_id?, num_candidates, horizon, action_repeat, precision, memory_policy, chunk_size? }` | `{ feasible: bool, bytes: {weights, prefix, cow, transient_peak, host_pinned}, recommended_chunk, est_step_calls, est_wall_s_range?, roofline_class, warnings: [str] }` | Read-only / idempotent | Mandatory dry-run planner; exposes transient spike (e.g., `+1× KV`) and flags `OOM` or `host_sync_ops > 0` before execution. |
| `create_state` | `{ model_id, observation_ref \| latent_ref, metadata, transfer_policy?, ttl_s?, idempotency_key? }` | `{ state_id, generation, model_id, snapshot_mode, bytes_reserved, device, frozen: true }` | Mutates arena (idempotent w/ key) | Reserves `immutable_prefix_bytes` in `MemoryLedger`; rejects oversized payloads via `InsufficientMemoryBudget`. |
| `fork_state` | `{ parent_state_id, num_branches, memory_policy, labels?, idempotency_key? }` | `{ branch_group_id, branch_ids: [(id, gen)], bytes_delta, mode_used, copy_bytes }` | Mutates arena (idempotent w/ key) | Enforces `PrefixHandle` immutability; reports `copy_bytes == 0` for true CoW/shared prefix, or explicit replay cost for `PrefixReplayFallback`. |
| `execute_rollouts` | `{ state_id \| branch_group_id, action_spec_ref \| inline_actions, horizon, action_repeat, chunk_size?, precision, budget: {max_vram_bytes, max_wall_s, max_step_calls}, transfer_policy, seed, retention_policy, pruning_policy?, async_mode }` | `{ exec_id, status, completed_candidates, pruned_candidates, peak_bytes, host_copy_bytes, wall_s, result_handle, trace_id, seed_used }` | Mutates GPU exec state | Hard admission via `estimate_resources`; cooperates with `CancellationToken` at chunk/step boundaries; aborts with `BudgetExceeded` or `UnexpectedHostCopy` if policy violated. |
| `rank_trajectories` | `{ result_handle, goal_ref, objective, uncertainty_penalty, top_k, tie_break: "lowest_index", return_actions, return_scores }` | `{ ranked: [{candidate_idx, score_fp32, uncertainty?, view_scores?, action_seq_ref}], score_dtype: "fp32", num_evaluated, num_tied_at_cutoff }` | Read-only (may allocate small top-k buffer) | FP32 accumulation + deterministic tie-break; bounded result size (large action tensors returned by handle/ref, not stuffed in MCP text). |
| `profile_execution` | `{ exec_id \| target_spec, mode: "lightweight_nvtx" \| "cupti" \| "nsys_cmd" \| "ncu_cmd", repeat_warmup, repeat_measure }` | `{ breakdown: {dtoh_s, htod_s, d2d_s, kernel_s, alloc_s, host_sync_s}, peak_alloc_bytes, peak_resv_bytes, host_sync_ops, achieved_bw_gbs?, roofline_bound?, artifact_refs }` | Read-only/diagnostic (isolated run if `cupti`) | Distinguishes host DtoH/sync mistakes from real GPU compute; emits Gatekeeper-compatible JSON. Never launches Slurm jobs silently. |
| `compare_backends` | `{ workload_ref, baseline_backend, candidate_backend, tolerance: {max_abs_err, max_rel_err, require_top1_match, elite_k?}, seed, device_id? }` | `{ passed: bool, speedup_median, speedup_p95, vram_delta_bytes, max_abs_diff, max_rel_diff, top1_flips, elite_overlap?, sanitizer_status?, evidence_ref }` | Diagnostic | Enforces **invariant-first** comparison (same seed + fixed candidate actions, matching `t0_memory` protocol). Fails closed on tolerance breach. |
| `export_trace` | `{ exec_id \| trace_id, format: "jsonl" \| "chrome_trace" \| "parquet" \| "gatekeeper_json", include_env_manifest, out_path? }` | `{ artifact_uri, sha256, bytes, schema_version, provenance: {git_rev, toolchain, cuda_ver, arch, seed, model_id} }` | Read-only / writes trace artifact | Output path validated inside configured trace root (no arbitrary path traversal); redacts secrets/env tokens automatically. |
| `cancel_execution` | `{ exec_id, mode: "graceful_chunk" \| "abort_stream", release_state_handles? }` | `{ exec_id, prior_status, final_status: "cancelled" \| "already_done" \| "not_found", freed_bytes_pending, freed_bytes_reclaimed, wall_s_elapsed }` | Idempotent mutation | Signals `CancellationToken`, drains in-flight stream event before reclaiming ledger bytes (Invariant M4); safe to call repeatedly. |

### 4.2 Structured Error Taxonomy (Agent-Recoverable)

Every error returns `{ code, retryable, suggested_action, details }` — never opaque strings:

| Error Code | Retryable | Deterministic Agent Recovery |
|---|---|---|
| `InsufficientMemoryBudget` | Yes | Retry with `details.suggested_chunk` or smaller `retention_policy` / `precision` |
| `UnexpectedHostCopy` | No (policy) | Inspect `details.op`; switch backend/kernel or explicitly opt into `AllowStagedCopy` |
| `SnapshotUnsupported` | Yes | Switch `memory_policy` to `PrefixReplayFallback` or `FullClone` |
| `IncompatibleEmbodiment` | No | Partition batch by embodiment ID before calling `execute_rollouts` |
| `ShapeOrStrideMismatch` | No | Validate layout via `discover_capabilities` / explicitly materialize contiguous buffer |
| `BudgetExceeded` | Yes | Raise `max_wall_s` / `max_step_calls` or enable chunking/pruning |
| `DeterminismCheckFailed` | No | Quarantine candidate backend; report diff JSON via `export_trace` |
| `HandleExpired` | Yes | Re-create state/fork via `create_state` (generation counter mismatch) |
| `Cancelled` | — | Confirm reclaimed bytes via `cancel_execution` / `estimate_resources` |
| `BackendUnavailable` | Yes | Fall back to listed fallback kernel/backend reported by `discover_capabilities` |

### 4.3 Security & Lifecycle Defaults
- Bound local MCP (`stdio`) or loopback gRPC (`127.0.0.1`) by default; explicit auth token required for non-loopback binds.
- Per-session state TTL + LRU eviction protects shared GPUs from abandoned agent handles.
- Every `exec_id` records immutable provenance (git commit, Rust/CUDA toolchain, GPU arch, seed, model checksum) so `export_trace` feeds straight into Gatekeeper evidence.

---

## 5. Strict Phase Gates (`v0.1 → v0.2 → v0.3 → v1.0`)

Every phase requires signed-off evidence from **BranchRT Profiler & Gatekeeper** (`work/gate0_bottleneck_spec.md`, *pending*) before the next phase starts. **No speculative build-out ahead of gates.**

> **Timing context:** With ICWM (Jan 8), ICML (Jan 22), and MICCAI (Feb 25) imminent, execute **Gate 0 + v0.1 spec/shortlist only** until conference deadlines clear; keep the BranchRT team at 3 Agents.

```text
Gate 0 (Profiler evidence) ──► v0.1 Standalone Kernels ──► v0.2 Arena + Chunked Executor ──► v0.3 Adapters + Agent API ──► v1.0 Production
         │                              │                            │                              │
    NO-GO if only                  NO-GO if fails              NO-GO if residual             NO-GO if API adds
    host bugs remain              7-point pub gate             memory/launch < threshold      >5% orchestration overhead
```

| Phase | Gate / Prerequisite | In-Scope Deliverables | Hard Numeric GO Criteria (Verify on Target HW) | NO-GO / Pivot Action |
|---|---|---|---|---|
| **Gate 0** *(pre-code)* | `BranchRT Profiler & Gatekeeper` delivers `work/gate0_bottleneck_spec.md` | Post-`keep_gpu` `nsys` + `ncu` roofline profiles separating host mistakes (`features.cpu()`, `compute_new_pose`, `gc.collect()`) from true GPU hotspots across **RoboJEPA 22M/1B**, **LeWM PushT**, and **GeoSurg spatial ops** on ≥2 archs (target GB10 `sm_121`, H200 `sm_90`, L40S `sm_89`). | Identifies ≥1 real post-fix hotspot (KV/state D2D copy, concat/alloc transient, launch overhead, or spatial op) accounting for meaningful step time or VRAM cap (target thresholds finalized in Gatekeeper spec). | If residual time is ≥85–90% optimal flash-attn/GEMM with zero avoidable memory/sync traffic → **halt full runtime build**; pivot solely to standalone kernels + thin Python fixes. |
| **v0.1** *(Standalone Kernels)* | Gate 0 **GO** on ≥1 kernel target + `work/v01_kernel_shortlist.md` | Minimal `branchrt-core` types + `branchrt-kernels` (top ≤3 ROI kernels only, e.g., fused SE(3) pose step replacing `compute_new_pose`, trajectory reduction / masked compaction / segmented top-k as Gate-0 selects) using `cutile-rs` → `cuda-oxide` → CUDA C++/Triton fallback. Packaged via `hf-kernel-builder` (`tvm-ffi` + DLPack, ABI3) under personal HF Hub namespace. | **All 7 gates** from `cuda-rust-hf-kernels`: (1) FP64/FP32 math ref; (2) randomized + adversarial shape/stride/NaN tests; (3) clean `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`, `synccheck`); (4) documented error tol per dtype; (5) gradcheck if differentiable; (6) steady-state latency + GB/s or TFLOP/s + VRAM win vs PyTorch eager, `torch.compile`, and closest lib (Warp/cuRobo/Triton/CUTLASS) on **≥2 GPU archs**; (7) pinned reproducible build + JSON artifact. | Drop any kernel that fails to beat closest library/Triton on target archs or fails sanitizer; keep fallback path documented. |
| **v0.2** *(State Arena + Chunked Executor)* | Gate 0 confirms **KV/state memory or alloc/concat stall** (e.g., 1B `+1× KV` cache-fill transient `~367 MB/cand`, 22M `B=1024` OOM, or LeWM `torch.cat` loop) **and** v0.1 passes | `branchrt-arena` (`MemoryLedger`, immutable `PrefixHandle`, CoW slab / ring-indexed KV pool, pinned staging, stream-ordered drop) + `branchrt-sched` (chunk planner, cancellation) + minimal `branchrt-py` test harness. Zero-silent-copy enforcement (`H1–H3`, `M1–M4`, `C1–C4`, `D1–D4`). | (1) **Zero** silent DtoH/HtoD in `execute_rollouts` (`host_copy_bytes == 0`, `host_sync_ops == 0`). (2) **Zero leak** post-exec/post-cancel (`Δalloc == 0` after event drain). (3) **Batch invariance** (fixed 1024-cand, 20 states): `0/20` top-1 flips, `20/20` elite-20 overlap, `max|Δscore| ≤ 1.2e-7` (matching `t0_memory`). (4) **Memory win**: removes `+1×` cache-fill transient (enabling higher `B_chunk` or lower peak VRAM on 1B within 60 GB bar) **and/or** measurable end-to-end speedup over `keep_gpu` + `chunk` baseline with `expandable_segments`. (5) `compute-sanitizer` clean. | If ring-KV/CoW fails to lift `B_chunk` or beat PyTorch `expandable_segments` + `chunk`, keep arena strictly as a thin `MemoryLedger` + DLPack validator; do **not** build continuous batching. |
| **v0.3** *(World-Model Adapters + Agent Control Plane)* | v0.2 **GO** (or scoped minimal ledger GO) | Real adapters for **RoboJEPA** (22M/1B), **LeWorldModel PushT**, and **GeoSurg-style** planner (w/ `PrefixReplayFallback` where snapshot fails G0); `branchrt-mcp` (`ExecutionService` + all **10 typed MCP tools**, CLI, Tonic gRPC, trace export, cancellation); continuous batching / GPU pruning **only if** Gatekeeper shows multi-request or early-prune ROI. | (1) **Parity:** LeWM PushT matches baseline (`48/50` ± statistical noise band, same seed=42 eval) with equal or faster wall time; RoboJEPA matches `t0_memory` invariance; GeoSurg adapter passes **A/A repeatability** under `C0`/`G0` (or explicit `PrefixReplayFallback` verification). (2) **Overhead:** Rust MCP/gRPC/PyO3 control plane adds `<5%` (or documented ms cap) end-to-end over direct harness call. (3) **Safety chaos tests:** induced OOM triggers `InsufficientMemoryBudget` cleanly; induced `.cpu()` triggers `UnexpectedHostCopy`; mid-rollout `cancel_execution` reclaims 100% of ledger bytes. (4) **Multi-arch:** tested on ≥2 of GB10 / H200 / L40S. | Defer continuous batching / Tonic gRPC clustering if single-user research workflows show no multi-tenant queue demand; ship MCP + CLI first. |
| **v1.0** *(Production Release)* | v0.3 **GO** across ≥2 model adapters & ≥2 GPU archs | Frozen semver APIs (`branchrt-core`, `branchrt-py`, MCP schema v1, gRPC `branchrt.v1`), `mdBook` docs, reproducible benchmark suite & JSON archive, Nix/Cargo/`hf-kernel-builder` CI matrix, crates.io / PyPI / HF Hub releases (upstream PR candidates to `kernels-community-rs`). | Reproducible end-to-end benchmarks across **all 3 archs** (GB10 `sm_121`, H200 `sm_90`, L40S `sm_89`); zero known UB/sanitizer issues; documented fallback matrix and compatibility policy; external researcher install smoke test passes from clean env. | Hold at v0.x release candidate until cross-arch CI + external clean-env smoke pass. |

---

## 6. Open Questions Deferred to Sibling Docs

1. **Exact Gate-0 numeric cutoffs** (bandwidth % of peak, residual alloc/concat ms share, target speedup bar per arch) → owned by **BranchRT Profiler & Gatekeeper** (`work/gate0_bottleneck_spec.md`).
2. **Exact v0.1 kernel shortlist (≤3 ops)** and `cutile-rs` vs `cuda-oxide` vs CUDA C++/Triton selection after checking Warp, cuRobo, MCTX, and `kernels-community-rs` → owned by **BranchRT Kernels (CUDA Rust & HF)** (`work/v01_kernel_shortlist.md`).
3. **CUDA Rust toolchain compatibility on GB10 ARM64 (`sm_121`) + Calder H200 (`sm_90`) + Aire L40S (`sm_89`)** → verify exact compiler/CUDA 13+ versions before writing `rust-toolchain.toml` (local Windows dev host has `nvcc` 13.4; cluster versions unverified here).
4. **Adaptive pruning semantics:** whether GPU-side branch pruning is permitted for RoboJEPA/LeWM evaluation runs (strictly **off** by default for exact invariance; opt-in `pruning_policy` for online planning budgets only).
5. **Continuous batching ROI:** defer until multi-agent/multi-episode concurrent planning demand is measured beyond single-trajectory `execute_rollouts`.
