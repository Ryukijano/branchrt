# BranchRT Revised Architecture Baseline (2026-12-28)

**Status:** Canonical design baseline (supersedes Draft v0.1 in `docs/architecture_blueprint.md` where conflicts exist; preserves all verified Phase-1/cross-arch evidence logs unchanged).  
**Date:** 2026-12-28  
**Synthesis:** Gemini architectural spec + all **10 corrections** from the Dec 28 architectural review + verified evidence from DGX Spark (`GB10 sm_121a`) and Aire (`L40S sm_89`).  
**Honesty rule:** Measured numbers cite repo artifacts directly. Targets, projections, and unmeasured models (`Cosmos3-Nano`, `V-JEPA 2-AC`, Calder `H200`, Isambard `GH200`) are explicitly marked as *design spec* or *pending*.

---

## 1. Summary of the 10 Dec 28 Architectural Corrections

| # | Correction | Canonical Baseline Rule |
|---:|---|---|
| 1 | **Three independent optimization layers** | `ModelAcceleration` (L1), `PersistentExecution` (L2), and `BranchedPlanning` (L3) are decoupled. L1 `optimize()` works standalone without requiring arenas, KV caches, or branching. |
| 2 | **Control-plane vs. data-plane State IR** | `StateSchema` validates once at session init and compiles into flat SoA `CompiledStateLayout`. Hot-path calls address components via `ComponentSlot(u16)` + `BranchSlot(u32)` (bridged from existing `BranchId(u64)`), with zero `Vec<StateComponent>` allocation on hot paths. |
| 3 | **V-JEPA 2-AC token interleaving** | Upstream predictor interleaves `[a, s, (e), x]` over `16×16 = 256` visual patches → **`258` tokens/unit** (`use_extrinsics=false`) or **`259`** (`use_extrinsics=true`), **NOT `256`**. Neither is divisible by 16 (`padded_tokens = 272 = 17×16`); schema rejects false `exact_page_aligned=true`. |
| 4 | **AR video diffusion state completeness** | Cosmos3-Nano / AR video diffusion requires 6 distinct component roles: `TextConditioningKv` (UND encode-once immutable), `KvCache` (committed clean GEN KV), `ActiveNoisyChunk` (non-shareable scratch), `RngState` (Philox seed/offset), `SchedulerStep`, and `VaeConvState` (`AutoencoderKLWan`). |
| 5 | **Scoped competitive reality** | vLLM-Omni RFC #4497 and `max_num_seqs=1` constraints apply to **specific diffusion/omni runner implementations and configs**, never generalized to "the whole vLLM-Omni framework." |
| 6 | **Population-level conformal verification** | Nonconformity score takes the worst candidate inside each branch set $\mathcal{B}_j$: $S_j = \max_{i \in \mathcal{B}_j} |J_{ji}^{\text{ref}} - \hat{J}_{ji}| / (u_{ji} + \eta)$, guaranteeing uniform branch-set error control rather than naive marginal per-candidate coverage. |
| 7 | **BF16/numerical vs. real-world decision metrics** | Strictly separate numerical parity (`max|Δscore|`, cosine, bitwise exactness) from decision/task metrics (top-1 flips, elite-20 overlap, PushT success rate, counterfactual contrast repeatability, E-AURC). |
| 8 | **Revised 6-stage roadmap** | `1A Data Plane → 1B Two real JEPA models → 1C Real diffusion WM (Cosmos3-Nano cached on Spark) → 2A Exact cross-model opt → 2B Approximate opt → 3 Autotuning & public distribution`. |
| 9 | **Diffusion caching matrix** | Keep caching **active** for non-distilled **20–50 step** diffusion regimes; treat **3–4 step** distilled regimes and **JEPA** (prefix/KV sharing, not denoising-step cache) separately. |
| 10 | **4-track kernel audit + HW/DLPack caveats + independent verifier** | Maintain `cutile-rs`, `cuda-oxide`, CUDA C++ `.cu`, and Triton/`torch.compile` baseline tracks with mandatory upstream audits; document `cudaMallocManaged` & DLPack caveats on unified-memory GB10; enforce Author / Gatekeeper / Independent Verifier role separation. |

---

## 2. Three Independent Optimization Layers & Public API

BranchRT exposes three composable layers that users adopt incrementally — **zero forced adoption of higher layers**:

| Layer | Enum (`branchrt-core`) | Python Entrypoint | What It Owns | Requires Branching? |
|---|---|---|---|---|
| **Layer 1** | `OptimizationLayer::ModelAcceleration` | `branchrt.optimize(model, *, hardware="auto", precision="auto", compile=True, memory_budget=None, fidelity="validate", layer="model_acceleration")` | Single-model fusion, compilation gating, precision contract, kernel dispatch | **No** |
| **Layer 2** | `OptimizationLayer::PersistentExecution` | `optimize(..., layer="persistent_execution")` + `StateSchemaSpec` | Static state layout, arena slabs, rolling ring buffers, persistent step plans (e.g., Cosmos3-Nano streaming decode) | **No** |
| **Layer 3** | `OptimizationLayer::BranchedPlanning` | `branchrt.WorldEngine(model, *, state_schema=None, memory_budget=None, backend="auto")` | `.encode(obs)`, `.fork(state, count=...)`, `.rollout(branches, actions)`, `.rank(futures, objective=...)`, `.capabilities()` | **Yes** |

**Strict honesty invariants for `branchrt.api`:**
- `optimize(...)` returns `OptimizedModel` wrapping an explicit `OptimizationPlan`. When no native optimization pass executes, `applied_passes == ()`, `pass_through_eager == True`, and `measured_speedup is None`.
- `WorldEngine(..., backend="cuda")` **fails closed** with `NotImplementedError` rather than silently falling back to mock/schema execution.
- `WorldEngine(..., backend="native")` fails closed (`RuntimeError` when `branchrt._native` is unbuilt; `NotImplementedError` while `PyCallbackAdapter` + real CUDA rollout kernels remain unwired).
- `WorldEngine(..., backend="auto")` resolves explicitly to `"schema"` (metadata & contract validation mode; `.rollout()` / `.rank()` raise `NotImplementedError`). Synthetic dry-runs require explicit opt-in `backend="mock"` and always report `supports_real_gpu_rollout=False`.

---

## 3. Control-Plane vs. Data-Plane State IR (`branchrt-core`)

To eliminate string lookups, heap churn, and ad-hoc per-model state structs on hot rollout paths:

```mermaid
flowchart LR
    S["StateSchema (Control Plane, session init)"] --> V["Strict Validation (align, overflow, shareability, page boundaries)"]
    V -->|"Err(BranchError::InvalidConfig)"| X["Fail Closed"]
    V -->|"Ok"| C["CompiledStateLayout (Flat SoA Arrays)"]
    C --> D["Data Plane Hot Path: ComponentSlot(u16) + BranchSlot(u32)"]
    C --> L["to_memory_buckets() -> MemoryLedger Admission"]
```

- **New policy enums (`crates/branchrt-core/src/policy.rs`):**
  - `PrefixInvariance`: `ExactCausal`, `BlockCausalCommitted { tokens_per_unit: u32 }`, `NonShareable`.
  - `ForkSemantics`: `SharePlusAppendPaged { page_tokens: u32 }`, `RollingWindowIndirection { window_units: u32 }`, `DenseSnapshot { bytes_per_branch: u64 }`.
  - `OptimizationLayer`: `ModelAcceleration`, `PersistentExecution`, `BranchedPlanning`.
  - `StateComponentKind`: `KvCache`, `LatentRing`, `PoseActionState`, `TextConditioningKv`, `ActiveNoisyChunk`, `RngState`, `SchedulerStep`, `VaeConvState`, `Custom`.
- **Fail-closed compile-time (init-time) invariants (`crates/branchrt-core/src/schema.rs`):**
  1. `ActiveNoisyChunk` MUST be `NonShareable`, MUST NOT use `SharePlusAppendPaged`, and MUST NOT be `read_only_after_init` (active denoising scratch is never shareable mid-chunk).
  2. Any `NonShareable` component MUST NOT use `SharePlusAppendPaged`, MUST have `shared_prefix_bytes == 0`, and MUST NOT be `read_only_after_init`.
  3. `TextConditioningKv` MUST be `read_only_after_init == true` (encode-once immutable).
  4. `SharePlusAppendPaged { page_tokens }` checks exact unit divisibility (`logical_tokens_per_unit % page_tokens == 0`): falsely setting `exact_page_aligned = true` (e.g., V-JEPA 2-AC `258` or `259` at `page_tokens = 16`) fails closed with `BranchError::InvalidConfig`, and non-divisible units MUST declare an aligned `padded_tokens_per_unit`.
  5. All alignments must be non-zero powers of two `>= dtype.alignment()`. All offsets/strides/totals use overflow-checked arithmetic (`checked_align_up`, `checked_mul`, `checked_add`).
  6. Compact IDs: `ComponentSlot(u16)` + `BranchSlot(u32)` index flat SoA arrays in O(1) without allocating `Vec<StateComponent>` on hot paths. Existing `ids::BranchId(u64)` is preserved untouched; `BranchSlot::try_from_branch_id` converts safely at the boundary.

---

## 4. Scoped Competitive Reality (vLLM-Omni RFC #4497 & `max_num_seqs=1`)

We avoid overclaiming against entire frameworks:

- **Precisely scoped observations:** Specific diffusion/omni runner implementations and RFCs — notably **vLLM-Omni RFC #4497** and concrete runner configurations constrained to **`max_num_seqs=1`** — optimize single-sequence or linear prompt→generation flows rather than branched multi-future world-model state trees.
- **What NOT to claim:** Do not generalize `max_num_seqs=1` or RFC #4497's scope to "the entire vLLM-Omni framework cannot batch or support caching." Upstream runners evolve quickly; every competitive comparison must pin a specific commit/runner config and measure against it directly.
- **BranchRT's actual differentiation:**
  1. Model-agnostic **world-model State IR** spanning paged KV, fixed-length `[CLS]` latent rings, causal video VAE conv states, Philox RNG/scheduler state, and simulator `PrefixReplayFallback`.
  2. Strict zero-silent-copy / zero-hidden-upcast memory ledger (unified-memory-aware for GB10).
  3. **Population-level conformal branch-and-verify** separating numerical error from planning decision flips.
  4. Independent Layer 1 → 2 → 3 API usable on a single model without mandatory serving infrastructure.

---

## 5. Target Model Classes (Corrected Token & State Layouts)

| Model Class | Logical Unit Tokens | Padded Stride (`page=16`) | Exact Page-Aligned? | Primary Components & Semantics | Default Layer |
|---|---:|---:|---|---|---|
| **RoboJEPA-22M** (2-view 240p) | **602** | **608** (`38×16`) | **No** (`602 % 16 = 10`) | `kv_cache` (`KvCache`, `BlockCausalCommitted{602}`, `SharePlusAppendPaged{16}`), `pose_action_state` (`NonShareable`, `DenseSnapshot`) | `BranchedPlanning` |
| **V-JEPA 2-AC** (`16×16=256` patches, interleaved **`[a, s, (e), x]`**) | **258** (`has_extrinsics=false`) / **259** (`has_extrinsics=true`) *(NOT 256!)* | **272** (`17×16`) | **No** (`258 % 16 = 2`, `259 % 16 = 3`) | `kv_cache` (`KvCache`, `BlockCausalCommitted{258\|259}`, `SharePlusAppendPaged{16}`), `pose_action_state` (`NonShareable`, `DenseSnapshot`) | `BranchedPlanning` |
| **LeWorldModel PushT** (`hist=3`, `D=192`) | **1** (`[CLS]`) | 1 (unpaged) | N/A (`DenseSnapshot`) | `latent_ring` (`LatentRing`, `DenseSnapshot { 3 * 192 * sizeof(dtype) }`), `action_ring` (`PoseActionState`, `DenseSnapshot`) | `ModelAcceleration` |
| **Cosmos3-Nano / AR Video Diffusion** | Configurable chunk (e.g., 256) | `next_multiple_of(chunk, 16)` | Only if `chunk % 16 == 0` | `und_text_kv` (`TextConditioningKv`, `ExactCausal`, read-only), `gen_clean_kv` (`KvCache`, `BlockCausalCommitted`), `active_noisy_chunk` (`ActiveNoisyChunk`, `NonShareable` scratch), `rng_state` (Philox seed/offset), `scheduler_step`, `vae_conv_state` (`AutoencoderKLWan`) | `PersistentExecution` |

> **Why the V-JEPA 2-AC correction matters:** Assuming 256 tokens/unit falsely implies exact alignment with 16-token KV pages (`256 % 16 == 0`), causing off-by-2 or off-by-3 stride corruption or hidden ragged page fragmentation when interleaving action (`a`), state (`s`), and optional extrinsics (`e`) tokens with the 256 visual patches (`x`). The State IR enforces `258`/`259` explicitly and rejects `exact_page_aligned=true`.

> **Sizing note:** Default layer/head/byte parameters in `StateSchema::vjepa2_ac` and `StateSchema::cosmos3_nano` are *structural sizing defaults*, not measured checkpoint byte totals. Measured checkpoint configs must be supplied via `*_with_dims` / `*_with_sizes` before real admission gating.

---

## 6. Population-Level Conformal Branch-and-Verify & Metric Separation

### 6.1 Nonconformity Score (Uniform Branch-Set Coverage)

When an approximate Layer-2B backend evaluates a batch/branch set $\mathcal{B}_j$ with predicted scores $\hat{J}_{ji}$, uncertainty scales $u_{ji} \ge 0$, small stabilizer $\eta > 0$, and reference scores $J_{ji}^{\text{ref}}$:

$$
S_j = \max_{i \in \mathcal{B}_j} \frac{\left|J_{ji}^{\text{ref}} - \hat{J}_{ji}\right|}{u_{ji} + \eta}
$$

Over $n$ exchangeable calibration episodes/branch sets $\{S_1, \dots, S_n\}$, take the finite-sample conformal quantile:

$$
\hat{q}_{1-\alpha} = \operatorname{Quantile}\!\left(\frac{\lceil (n + 1)(1 - \alpha) \rceil}{n};\; \{S_1, \dots, S_n, +\infty\}\right)
$$

At runtime, candidate $i$ in a new branch set $\mathcal{B}_{\text{new}}$ carries the simultaneous error envelope $\left[\hat{J}_i - \hat{q}_{1-\alpha}(u_i + \eta),\; \hat{J}_i + \hat{q}_{1-\alpha}(u_i + \eta)\right]$. A branch may be safely pruned relative to the current lower bound of the incumbent best **only** when its upper conformal bound falls strictly below that lower bound; otherwise it escalates to exact verification (`Branch-and-Verify`).

### 6.2 Strict Separation of Metric Classes

Never conflate numerical tolerance checks with decision quality:

| Metric Class | Measures | Examples | Must NOT Be Used As Proxy For |
|---|---|---|---|
| **Numerical / BF16 Parity** | Arithmetic agreement between candidate backend and reference | `max|Δscore|`, relative L2/L∞, cosine similarity, bitwise exactness (`identity` K1) | Task success rate, planning robustness, or real-world closed-loop safety |
| **Real-World Decision / Task** | Outcome invariance & planning utility | Top-1 flip count (`0/20`), elite-20 overlap (`20/20`), PushT success (`48/50` baseline), counterfactual contrast `ΔX*(A,B)` repeatability, E-AURC / coverage | Low-level kernel UB/NaN safety or exact tensor alignment |

---

## 7. Revised 6-Stage Roadmap

```mermaid
flowchart LR
    S1A["1A: Data Plane (Core IR, Arena, Ledger, DLPack)"] --> S1B["1B: Two Real JEPA Models (RoboJEPA + V-JEPA 2-AC / LeWM)"]
    S1B --> S1C["1C: Real Diffusion WM (Cosmos3-Nano cached on Spark)"]
    S1C --> S2A["2A: Exact Cross-Model Opt (zero-copy ring/prefix, RoPE, fused exact ops)"]
    S2A --> S2B["2B: Approximate Opt (INT8/FP8, caching, conformal branch-and-verify)"]
    S2B --> S3["3: Autotuning & Public Distribution (multi-arch CI, HF Hub, PyPI/crates.io)"]
```

| Stage | Scope | Key Exit Gate |
|---|---|---|
| **1A — Data Plane** | Control-plane `StateSchema` → SoA `CompiledStateLayout`, `MemoryLedger`, generational handles, DLPack validation, zero-silent-copy enforcement | Zero-dep `branchrt-core` + arena/sched/py tests pass; fail-closed invalid schemas & OOM admission verified |
| **1B — Two Real JEPA Models** | Real checkpoint rollout & parity for **RoboJEPA (22M/1B)** + second JEPA (**V-JEPA 2-AC** with 258/259 layout and/or **LeWM PushT**) | Real-checkpoint decision invariance (`0/20` top-1 flips or PushT parity band), zero leak post-event drain |
| **1C — Real Diffusion WM** | Real **`Cosmos3-Nano`** (cached on DGX Spark) exercising all 6 state roles (`und_text_kv`, `gen_clean_kv`, `active_noisy_chunk`, `rng_state`, `scheduler_step`, `vae_conv_state`) | Deterministic Philox replay parity + zero cross-branch leakage of `active_noisy_chunk` / `vae_conv_state` |
| **2A — Exact Cross-Model Opt** | Lossless wins shared across models (shared prefix slabs, ring KV, static RoPE cache, exact fused reductions, CUDA Graphs where sync-free) | Beats **both** eager and `torch.compile` on ≥2 architectures; `compute-sanitizer` clean across all 4 tools |
| **2B — Approximate Opt** | Lossy optimizations (KV `quant_i8_sym`, FP8/NVFP4 where supported, non-distilled diffusion caching, adaptive pruning) | Passes **population-level conformal branch-and-verify** + separated numerical AND decision metrics |
| **3 — Autotuning & Distribution** | Per-arch autotuning (`sm_121a`, `sm_89`, `sm_90`), Nix/`hf-kernel-builder` packaging, crates.io / PyPI / HF Hub releases | Clean-env external smoke test + cross-arch reproducible JSON benchmark archive |

---

## 8. Diffusion Caching Matrix

Caching strategy depends on denoising-step regime — **do not disable caching globally just because few-step distilled models exist**:

| Regime | Typical Steps | Step/Feature Caching? | Primary BranchRT Optimization Focus |
|---|---:|---|---|
| **Distilled / Few-step diffusion** | **3–4 steps** | Minimal / usually OFF (low step reuse; overhead can exceed savings) | Shared `und_text_kv`, committed `gen_clean_kv`, persistent `vae_conv_state`, low-overhead dispatch / graph capture |
| **Non-distilled video / AR diffusion** | **20–50 steps** | **ACTIVE** (reuse/cache slow-changing activations/features across adjacent denoising steps, gated by conformal verification in Stage 2B) | Exact prefix KV sharing (`und_text_kv` + committed chunks) **plus** step/feature caching & scheduler-aware invalidation |
| **JEPA latent world models** | **1 pass / step** (no denoising loop) | N/A for denoising steps — use **KV/prefix caching + static RoPE table cache** | Eliminate `features.cpu()` / `compute_new_pose()` syncs, `+1×` roll transients, and redundant prefix copies |

---

## 9. 4-Track HF CUDA Rust Kernel Program & Upstream Audit Rule

Standalone kernels stay decoupled from the BranchRT runtime workspace so they remain independently publishable under HF Hub (`tvm-ffi` + DLPack, ABI3):

| Track | Technology | Role & Current Evidence |
|---:|---|---|
| **1** | **`cutile-rs`** (CUDA Tile IR, stable Rust `1.89+`) | Regular tiled reductions / K2 (`traj_risk_reduce`). Requires CUDA/tileiras ≥13.2/13.3 (Spark currently has system CUDA `13.0.88`, though a separate Python venv has `nvidia_cuda_tileiras-13.3.36`). |
| **2** | **`cuda-oxide`** (SIMT, pinned `nightly-2026-08-28`, rev `55fa8034...`) | Irregular multi-layer gather-scatter (K1), warp-ballot/shuffle ops, fused axial RoPE+KV. Already builds natively for `sm_121a` on Spark. |
| **3** | **CUDA C++ (`.cu` fallback)** | Identical ABI safety net when `cuda-oxide` or `cutile-rs` hits compiler/platform gaps. Validated across Spark GB10 and Aire L40S (`memcheck`/`racecheck`/`initcheck`/`synccheck` clean). |
| **4** | **Triton / `torch.compile` Baseline + Packaging** | Mandatory competitive baseline before claiming wins + `hf-kernel-builder` / `tvm-ffi` / DLPack packaging boundary. |

**Mandatory Upstream Audit Rule:**
Before designing or promoting any custom kernel, audit mature upstream ecosystems (**NVIDIA Warp, cuRobo, CCCL/CUB, FlashAttention-2/3, FlashInfer, cuBLASLt, `kernels-community-rs`, and `torch.compile`**). **Never headline eager-only speedups** when `torch.compile` matches the kernel!
- *Verified Aire L40S evidence (`reports/crossarch/CROSSARCH_STATUS.md`, job `10234184`):* K1 contiguous `group_size=128` quant is **`1.040–1.044×`** vs `torch.compile` (separate-layer compiled loop **`0.998×` parity**), K1 dequant is **`1.026–1.058×`**, while fair `fp16` re-benchmarking of K2 Mode A (job `10267615`) measured **`0.899×`** vs `torch.compile` (`torch.compile` `3.434 ms` vs BranchRT `3.820 ms`, `669.1 GB/s`; pre-fix `1.797×` retired). Eager-only `6–16×` figures are diagnostic, never public headlines.

---

## 10. Hardware Assignment Table & Unified-Memory / DLPack Caveats

| Host / Hardware | Arch / Memory | Assigned Role | Current Status (2026-12-28) |
|---|---|---|---|
| **DGX Spark** (`spark-1240-tailscale`) | `GB10 sm_121a`, 128 GB unified LPDDR5X (`273 GB/s` nom., `231.9 GB/s` meas. triad), 24 MB L2 | Interactive dev, `cuda-oxide` builds, **`Cosmos3-Nano` cached locally**, bandwidth-bound profiling (`MemAvailable ≥ 25 GiB`) | Live (CUDA `13.0.88`, driver `580.173.02`, K1/RoPE/K2 verified) |
| **Aire** (Slurm) | `L40S sm_89`, 48 GB GDDR6 (`864 GB/s`), 96 MB L2 | Discrete-VRAM & L2 cache-cliff checks, full 4-tool sanitizer sweeps, `torch.compile` baselines | Live via WSL/Slurm (jobs `10222840`, `10234184`, `10234204`, `10267615` green — fair `fp16` K2 + hoisted-pointer RoPE + 4/4 sanitizers) |
| **Calder** (Slurm) | `H200 NVL sm_90`, 141 GB HBM3e (`4.8 TB/s`), 50 MB L2 | Final Hopper HBM3e rooflines & 1B scaling tests | Post-opt job `1427560` **completed** `2026-12-28T01:40:36Z` (`1387192` retained as pre-opt history) |
| **Isambard-AI** | `GH200 sm_90`, 95 GiB usable HBM3e (`4.0 TB/s`) | Historical RoboJEPA 22M/1B baseline host; real checkpoint runs when reopened | Logins closed until **2027-01-05** (*blocked*) |
| **Local Laptop** (Windows) | CPU / local CUDA 12.8 | Zero-dep `branchrt-core` cargo tests/clippy, pure-Python `api.py` & reference `pytest`, doc synthesis | Live (`cargo 1.100.1`, `Python 3.13.16`, `pytest 9.2.0`) |

**`cudaMallocManaged` & GB10 Unified-Memory Caveats:**
1. Do **not** assume `cudaMallocManaged` (`DL_CUDA_MANAGED = 13`) behaves like discrete VRAM (`DL_CUDA = 2`) or explicit `cuMemAllocHost` staging. Implicit page migration / faults stall hot paths and confound profiler timings.
2. On GB10 (`sm_121a`), **host-pinned staging shares physical LPDDR5X with GPU allocations**; `MemoryLedger` MUST charge `host_pinned_staging_bytes` against the unified DRAM ceiling and keep OS headroom (`≥20–25 GiB`).
3. Compile strictly for **`sm_121a`** (or `sm_121f`), never datacenter Blackwell `sm_100` (no `tcgen05`, TMEM, WGMMA, or DSMEM/clusters).

**DLPack Boundary Caveats:**
1. Preserve exact `device_code` distinction (`DL_CUDA = 2` vs `DL_CUDA_MANAGED = 13` vs `DL_CPU = 1` vs `DL_CUDA_HOST = 3`).
2. Propagate `DLPACK_FLAG_BITMASK_READ_ONLY (0x01)` on exported immutable prefix views (`TextConditioningKv`, committed shared KV prefixes).
3. Fail closed on dtype/alignment/stride mismatch (`ShapeOrStrideMismatch`) — **never** run silent `.contiguous()` or implicit float casts.
4. Keep idempotent refcounted deleters bound to stream-ordered completion events (no `Drop`-time free while kernels remain in flight).

---

## 11. Independent Verification Role Separation

To prevent self-graded benchmarks and conflated claims, every promoted milestone enforces three distinct roles:

1. **Author / Implementer** — writes State IR, kernels, adapters, or Python wrappers; runs local unit tests and submits code + exact reproduction commands.
2. **Profiler & Gatekeeper** — executes `nsys` / `ncu` / `compute-sanitizer` / `torch.compile` comparisons with locked warmup, seed, and hardware manifest; records raw logs, JSON, and clock-variance caveats.
3. **Independent Verifier** — audits claims against raw artifacts only (never prose summaries), verifies upstream non-redundancy, confirms separation of numerical vs. decision metrics and synthetic vs. real-checkpoint results, and signs off `GO / NO-GO / DONE_WITH_CONCERNS`.
