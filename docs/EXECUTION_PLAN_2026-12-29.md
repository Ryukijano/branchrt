# BranchRT Execution Plan (SWE-2.1 Ready)

**Date:** 2026-12-29 (updated post-T1..T4, CIRCLES-prioritized)  
**Baseline commit:** `58fe58c` (`main`, T1–T4 committed on top of `6d78a1f`)  
**Target executor:** Autonomous coding agents / Turnstone helpers  
**Source audits:** `reports/verification/AUDIT_2026-12-28.md`, `reports/crossarch/CROSSARCH_STATUS.md`, `docs/REVISED_ARCHITECTURE_2026-12-28.md`, and 2026-12-29 repo/Spark inspection.

---

## Rules of Engagement (Read First)

- **One task = one atomic commit.** Do not mix doc cleanups, Rust runtime edits, CUDA kernels, and CI edits in the same commit.
- **Stop at every acceptance gate.** Run the exact verification command listed for each task and record the exact output. Never report a task complete if a required test was skipped.
- **No external writes without human approval:** Do NOT run `git push`, `kernel-builder build-and-upload`, PyPI upload, or submit Slurm jobs unless explicitly instructed by the user.
- **No fake baselines:** Never headline eager-only PyTorch speedups. Any CUDA kernel speedup claim requires a valid `torch.compile` baseline and `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`, `synccheck`) green on the target GPU.
- **Keep `unsafe` isolated:** `crates/branchrt-arena/Cargo.toml:22` enforces `unsafe_code = "forbid"`. All CUDA FFI stays inside `crates/branchrt-cuda-sys`.
- **Do not edit unrelated files** or delete archived evidence under `reports/`.

---

## Status & CIRCLES Priority Order

- **Completed locally (T1–T4):**
  - `56df392` — **T1:** Doc consistency (`README.md`, `BRANCHRT_WRITEUP.md`, `docs/REVISED_ARCHITECTURE_2026-12-28.md`).
  - `4f7697d` — **T2:** Maturin wheel + 5 `@native` tests in `.github/workflows/ci.yml` + `kv-gather-rs/build.toml` metadata.
  - `b7b8782` — **T3:** F10 pure-Rust arena/scheduler/PyO3 async event gating + `branchrt-cuda-sys` workspace check (`96` Rust tests green).
  - `58fe58c` — **T4:** Gated `.github/workflows/hf-kernel-build.yml` (`workflow_dispatch`, `--create-pr`, `upload=false` default).

```text
Push main ─► CI verification (ci.yml 12/12 wheel tests + hf-kernel-build.yml)
         │
         ├─► Spark Stage 1B/1C (T8 JEPA tests/rollout + T9 Cosmos3-Edge 6-role isolation + PyCallbackAdapter)
         ├─► T6 (RoPE vectorize + GB10 / Aire L40S re-run — high Gate-0 share 22–26.5%)
         ├─► T5 (K2 vectorize on GB10 / L40S — benchmark vs torch.compile or retire custom CUDA fallback)
         └─► T7 (K1 H200 14% BW diagnosis + Calder Python.h / 4-tool sanitizers)
```

Note on CIRCLES prioritization: **Stage 1B/1C real-model proof + T6 RoPE** outrank **T5 K2** (only `0.4–2.0%` of RoboJEPA-22M step time in Gate-0; Inductor already runs `3.434 ms` vs `3.820 ms`). Keep `T5` cleanly gated: vectorize once and either beat `torch.compile` decisively or mark custom K2 CUDA retired in favor of Inductor.

---

## T1 [DONE — `56df392`] — Fix Stale Claims in Docs

**Goal:** Align all top-level docs to Aire L40S job `10267615`, Calder H200 job `1427560`, and DLPack flag `0x01`.  
**Complexity:** Trivial (5–10 min, docs only).

### Files & Exact Edits
1. `docs/REVISED_ARCHITECTURE_2026-12-28.md`
   - Line `~181` (§9 Mandatory Upstream Audit Rule): replace stale K2 `1.797×` (`6.809 ms → 3.790 ms`) with job `10267615` fair `fp16` result: **`0.899×`** (`torch.compile` `3.434 ms` vs BranchRT `3.820 ms`, `669.1 GB/s`; pre-fix `1.797×` retired).
   - Line `~187` (§10 Aire row): add job `10267615` (fair `fp16` K2 + hoisted-pointer RoPE + 4/4 sanitizers).
   - Line `~188` (§10 Calder row): replace "Job `1387192` submitted/pending (*no H200 result yet*)" with completed post-opt job **`1427560`** (`2026-12-28T01:40:36Z`; `1387192` retained as pre-opt history).
   - Line `~198` (§10 DLPack Boundary Caveats #2): replace `DLPACK_FLAG_BITMASK_READ_ONLY (0x80)` with **`0x01`** (per `integrations/hf_kernels/UPSTREAM_AUDIT_2026-12-28.md:107`).
2. `BRANCHRT_WRITEUP.md`
   - Line `4`: update "Calder H200 queued" → completed (`1427560`).
   - Line `~41` (§2): update "Calder H200 job submitted through the same Perch connection" → completed (`1427560`, partial baselines/sanitizers).
   - §4.3 latency table: update `axial RoPE/KV, L40S | 4.095 ms` → `4.021 ms` (job `10267615`, hoisted pointer tables).
   - §5: remove "because the Calder job is still queued" and note RoPE L40S reaches `686.8 GB/s`.
   - §11 #2: note L40S (`10267615`) is complete; only H200 remains.
3. `README.md`
   - Line `~96`: add link to `docs/REVISED_ARCHITECTURE_2026-12-28.md` alongside `docs/architecture_blueprint.md`.

### Acceptance Gate
```powershell
git grep -n -E "1\.797|0x80|job is still queued|H200 queued" docs/REVISED_ARCHITECTURE_2026-12-28.md BRANCHRT_WRITEUP.md README.md
```
- **Pass:** zero stale hits (only historical mentions explicitly labeled "retired" or "pre-fix" are allowed).
- **Suggested commit message:** `docs: sync revised architecture and writeup to Aire 10267615 and Calder 1427560`

---

## T2 [DONE — `4f7697d`] — Verify Built Native Wheel in CI (`branchrt-py`)

**Goal:** Ensure CI installs the wheel built by `maturin-action@v1` and runs all 5 `@native` Python tests with zero silent skips.  
**Complexity:** Small (15 min).

### Background (exact skipped tests in `crates/branchrt-py/tests_py/test_bindings.py:13-15`)
When `branchrt._NATIVE_AVAILABLE` is `False`, these 5 tests skip:
1. `test_error_codes_exposed` (line `56`)
2. `test_dlpack_validation_fail_closed` (line `64`)
3. `test_create_fork_execute_cancel` (line `85`)
4. `test_stale_handle_raises_structured_error` (line `112`)
5. `test_model_handle_and_token` (line `124`)

### Files & Exact Edits
1. `.github/workflows/ci.yml` (in job `build-wheels`):
   - Pin Rust toolchain via `dtolnay/rust-toolchain@master` (matching `rust-workspace`).
   - After `PyO3/maturin-action@v1`, add steps:
     - Install the built wheel (do **not** set `PYTHONPATH=crates/branchrt-py/python`, so Python imports the installed wheel):
       `python -m pip install pytest crates/branchrt-py/dist/*.whl`
     - Assert native module loaded:
       `python -c "import branchrt; assert branchrt._NATIVE_AVAILABLE, 'native module missing'"`
     - Run full Python test suite without skipping `@native`:
       `python -m pytest crates/branchrt-py/tests_py/test_api_layers.py crates/branchrt-py/tests_py/test_bindings.py -v --strict-markers -rs`
   - Optionally add `cargo test -p branchrt-py --features python` inside `rust-workspace` on Linux.

### Acceptance Gate
- Local YAML syntax check + local Python non-native tests:
  ```powershell
  python -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml'))"
  python -m pytest crates/branchrt-py/tests_py/test_api_layers.py crates/branchrt-py/tests_py/test_bindings.py -q
  ```
- On Linux CI (after user approves `git push`): `build-wheels` passes with **12 passed, 0 skipped** (all 5 `@native` tests executed).
- **Suggested commit message:** `ci: install and verify built branchrt-py wheel including all 5 native tests`

---

## T3 [DONE — `b7b8782`] — Remediate F10: Async `release_staging`, `cow_clone_slab`, Event Gating & `last_use` Pruning

**Goal:** Close audit item F10 (`reports/verification/AUDIT_2026-12-28.md:28, 120`) in pure Rust with CPU-backend tests and clean trait seams for `branchrt-cuda-sys`.  
**Complexity:** Medium (1–2 hrs).

### Files & Exact Edits
1. **Async `release_staging`** (`crates/branchrt-arena/src/arena.rs:189-203`, `staging.rs:11-33, 104-119`):
   - Mirror `SlabPool::begin_release`/`reclaim` by storing pending `(gate: EventId, lease: StagingLease)` entries in `Arena` (or `PinnedStagingPool`).
   - Add `Arena::begin_release_staging(&mut self, stream: StreamId, lease: StagingLease) -> Result<EventId, BranchError>` and `Arena::reclaim_staging_ready(&mut self) -> Result<usize, BranchError>`.
   - Only decrement `used_bytes`/`live_leases`, call `backend.free(lease.buffer)`, and call `ledger.mark_reclaimed(resv, gate)` when `self.events.poll(gate)? == EventStatus::Complete`.
   - Keep `release_staging` as a thin wrapper (or deprecate it) that documents its blocking/drain semantics only if existing callers require it.
2. **Backend copy method for `cow_clone_slab`** (`crates/branchrt-arena/src/backend.rs:50-65`, `arena.rs:124-136`):
   - Add `fn copy_device_to_device(&mut self, src: &Buffer, dst: &mut Buffer, stream: StreamId) -> Result<(), BranchError>` to `MemoryBackend` (default CPU impl copies slices; CUDA impl queues `cudaMemcpyAsync`).
   - Update `Arena::cow_clone_slab` to allocate `dst`, call `self.backend.copy_device_to_device(...)`, and record the copy event on `dst` (and `src`). Remove `.as_slice().to_vec()` from `Arena::cow_clone_slab`.
3. **Prune completed `Slab::last_use`** (`crates/branchrt-arena/src/slab.rs:41, 56-59, 138-167`):
   - Add `Slab::prune_complete<E: EventPoller>(&mut self, events: &E)` (or equivalent closure `FnMut(EventId) -> bool`) to drop entries where the event is already complete.
   - Call it inside `record_use` and `reclaim` so `last_use` stays bounded on long-running sessions.
4. **Central slab-lease registry / `CowBlockTable` drop safety** (`crates/branchrt-arena/src/cow.rs:19-22, 355-363`):
   - Add an optional pending-release queue (`Arc<Mutex<Vec<SlabId>>>` or lightweight registry handle) that `Drop for CowBlockTable` pushes to when `refs` hits `0`, and drain it in `Arena::reclaim_ready()` (do not break existing constructors — keep `new` default or add `with_release_queue`).
5. **Remove hardcoded `EventReadyNow`** (`crates/branchrt-py/src/engine.rs:186-197`, `crates/branchrt-sched/src/executor.rs:30-45`):
   - Parameterize `EngineInner::execute` to accept/store a `Box<dyn ReclaimHook>` (defaulting to the mock hook only in explicit CPU/mock tests), instead of hardcoding `&mut EventReadyNow`.
6. **Optional workspace wire-up** (`Cargo.toml:3-9`, `crates/branchrt-arena/Cargo.toml:15-19`):
   - Add `"crates/branchrt-cuda-sys"` to root `Cargo.toml` `members` and change `branchrt-arena/Cargo.toml` `cuda = ["dep:branchrt-cuda-sys"]` so CUDA async primitives (`CudaStream`, `CudaEvent`, `RetirementRing<T>`, `AllocationLedger`) are compiled and linked via feature flag without touching `unsafe_code = "forbid"` in `branchrt-arena`.
7. **Unit tests:** add tests verifying:
   - `begin_release_staging` keeps bytes reserved while event is pending and reclaims only after completion.
   - `cow_clone_slab` delegates through `MemoryBackend::copy_device_to_device` and records events.
   - `Slab::last_use` does not grow unboundedly across completed events.
   - Dropping the final `CowBlockTable` clone enqueues the slab for reclamation.

### Acceptance Gate
```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --manifest-path crates/branchrt-cuda-sys/Cargo.toml
```
- **Pass:** 0 warnings, all tests green (expected > 82 tests with new F10 tests).
- **Suggested commit message:** `arena,sched,py: remediate F10 async staging release, D2D cow clone, and event pruning`

---

## T4 [DONE — `58fe58c`] — Automate HF Kernels Packaging (`branchrt_kv_gather`)

**Goal:** Add a `workflow_dispatch` GitHub Actions job (using HF Jobs / `kernel-builder`) so Hub builds don't require local Nix on Windows or Spark.  
**Complexity:** Small (20–30 min).

### Current State
- `integrations/hf_kernels/branchrt_kv_gather/build.toml` (edition 6, `language = "cpp-cuda"`, `depends = ["torch"]`, ATen dynamic namespace `TORCH_EXTENSION_NAME`, license `Apache-2.0 OR MIT`).
- `integrations/hf_kernels/branchrt_kv_gather/flake.nix` exists, **no `flake.lock`**.
- `scripts/sync_sources.py --check` already runs in `.github/workflows/ci.yml`.
- Legacy `crates/branchrt-kernels/kv-gather-rs/build.toml` still has `license = "Apache-2.0"` and misleading `tvm-ffi-compatible` comment.

### Files & Exact Edits
1. Add `.github/workflows/hf-kernel-build.yml`:
   - Trigger: `workflow_dispatch` (with boolean input `upload`, default `false`) + `push` on `integrations/hf_kernels/branchrt_kv_gather/**`.
   - Steps: checkout → run `sync_sources.py --check` → run `generate_metadata.py --verify` → run Nix/`kernel-builder build-and-copy` (or HF Jobs launcher using `secrets.HF_TOKEN` when `upload == true`, passing `--create-pr` by default so nothing pushes straight to Hub main without review).
2. Align `crates/branchrt-kernels/kv-gather-rs/build.toml`:
   - Update `license = "Apache-2.0 OR MIT"` and clarify comment (ATen `torch-ext` binding in edition-6 package; `tvm-ffi` binding is a planned follow-up).
3. Document the exact `nix flake lock` + `workflow_dispatch` instructions in `integrations/hf_kernels/README.md` (and note clearly that `flake.lock` is generated on first Nix/CI run).

### Acceptance Gate
```powershell
python integrations/hf_kernels/branchrt_kv_gather/scripts/sync_sources.py --check
python -m pytest integrations/hf_kernels/tests -q
python -c "import yaml; yaml.safe_load(open('.github/workflows/hf-kernel-build.yml'))"
```
- **Pass:** source SHA-256 parity OK, `6/6` tests pass, valid workflow YAML. Do **not** trigger `upload=true` without user approval.
- **Suggested commit message:** `hf-kernels: add workflow_dispatch CI build skeleton and align legacy build.toml license`

---

## T5 — Vectorize K2 (`traj_risk_reduce.cu`) & Re-Run Aire L40S

**Goal:** Turn K2 from `0.899×` (`3.820 ms` vs `torch.compile` `3.434 ms` in job `10267615`) into a real win — or confirm honestly that `torch.compile` / `cutile-rs` should replace the custom CUDA kernel.  
**Complexity:** Medium (1 hr code + 10 min Aire job).

### Root Causes Found
In `crates/branchrt-kernels/traj-risk-rs/cuda/traj_risk_reduce.cu` (147 lines):
- `k_latent_goal_partial` (L39–100): scalar `load_f32(base, dtype, off)` (L15–19) with runtime `if (dtype == ...)` per element.
- `METRIC_COS` (L56–84): thread 0 serially sums `warp_acc[0..nwarps-1]` (L78–82).
- `k_combine` (L102–128): launched `<<<B, 32>>>` (L145) but only `threadIdx.x == 0` executes.
- Benchmark shape (`verify_spark.py:286`): `B=256 (in cuda_validate.sh), T=5, V=2, P=300, D=1664, fp16, metric="l1", gamma=0.9` (`n = 499,200`, divisible by 8).

### Exact Changes in `traj_risk_reduce.cu`
1. Template `k_latent_goal_partial` on dtype (`__half`, `__nv_bfloat16`, `float`) to remove per-element runtime dtype branching.
2. Add 16-byte aligned vectorized fast path (`((uintptr_t)z & 15) == 0 && ((uintptr_t)goal & 15) == 0`):
   - `fp16`: `uint4` loads (8 halves → 4×`__half2` → `__half22float2`), accumulate in `float`.
   - `bf16`: `uint4` loads (8 bfloat16 → 4×`__nv_bfloat162` → `__bfloat1622float2`), accumulate in `float`.
   - `fp32`: `float4` loads, accumulate in `float`.
   - Require `(P * D) % VEC == 0` for `L1`/`L2` and `D % VEC == 0` for `METRIC_COS`; keep existing scalar path as fallback for odd shapes (compact parity uses `P=5, D=7`).
3. Replace thread-0 serial `warp_acc` sum in `METRIC_COS` (L78–82) with `block_sum` (or `cub::BlockReduce<float, BLOCK>`).
4. In `k_combine`, parallelize `step_dist` copy across `threadIdx.x < V` when `V <= 32`.

### Acceptance Gate
1. Local CPU self-test:
   ```powershell
   python crates/branchrt-kernels/traj-risk-rs/verify_spark.py --self-test
   ```
2. On Aire L40S (`sm_89`, **only when user approves staging/submit**):
   - Build with `-arch=sm_89 -O3 -lineinfo -Xptxas=-v -std=c++17 -shared -Xcompiler -fPIC`
   - Run parity + fair `fp16` `torch.compile` bench:
     `python3 crates/branchrt-kernels/traj-risk-rs/verify_spark.py --so crates/branchrt-kernels/traj-risk-rs/build/libtraj_risk_reduce.so --bench --bench-batch 256 --out-json results/crossarch/aire-l40s-k2-vec_k2.json`
   - Run all 4 `compute-sanitizer` tools (`memcheck`, `racecheck`, `initcheck`, `synccheck`) with `--error-exitcode 91` and `--sanitizer-only`.
- **Pass:** 11/11 parity, 4/4 sanitizers `0 errors / 0 hazards`, **zero `nvcc` warnings**. Decision rule: if still `< 1.0×` vs `torch.compile`, document honestly and mark K2 CUDA fallback as superseded by Inductor for `fp16` L1.

---

## T6 — Vectorize Axial RoPE/KV (`axial_rope_kv.cu`) & Re-Run Aire L40S

**Goal:** Improve L40S latency beyond `4.021 ms / 686.75 GB/s` (job `10267615`) by removing inner 64-bit div/mod and scalar 2-element loads/stores.  
**Complexity:** Medium (1–1.5 hrs code + 10 min Aire job).

### Root Causes Found
In `crates/branchrt-kernels/axial-rope-kv-rs/cuda/axial_rope_kv.cu` (205 lines):
- Per-thread scalar 2-element loads/stores via runtime-branched `load_f32`/`store_f32` (L27–37).
- **6 runtime 64-bit div/mod ops** in Q branch (L83–87), **6** in K branch (L104–108), plus **3** for cache write (L133–135).
- Warp divergence at `if (task < q_total)` boundary (L81).
- Bench shape (`verify_spark.py:265`): `L=7, B=128, Hq=4, Hkv=4, N=602, D=128, T=8, S=602, fp16`.

### Exact Changes in `axial_rope_kv.cu`
1. Template on dtype (`__half`, `__nv_bfloat16`, `float`).
2. Add 3D/structured grid mapping (or fast-path separate Q and K kernels) to eliminate inner-loop 64-bit div/mod and `q_total` warp divergence.
3. For 16-byte aligned contiguous buffers with `D % 8 == 0` (bench `D=128` and compact parity `D=8` both match):
   - Process 4 pairs (8 `fp16`/`bf16` elements via `uint4`, or 2×`float4` for `fp32`) per thread.
   - Read `cos`/`sin` via `__ldg` (vectorized where aligned).
   - Compute rotation in fp32 via `__half22float2` / `__bfloat1622float2`, pack back with `__floats2half2_rn` / `__floats2bfloat162_rn`.
   - Keep scalar kernel as fallback for misaligned / non-multiple-of-8 `D`.

### Acceptance Gate
1. Local CPU self-test:
   ```powershell
   python crates/branchrt-kernels/axial-rope-kv-rs/verify_spark.py --self-test
   ```
2. On Aire L40S (`sm_89`, **only when user approves staging/submit**):
   - Run `verify_spark.py --so ... --bench --out-json results/crossarch/aire-l40s-rope-vec_rope.json`
   - Run all 4 `compute-sanitizer` tools (`--error-exitcode 91`, `--sanitizer-only`).
- **Pass:** 7/7 parity, 4/4 sanitizers `0 errors / 0 hazards`, latency improved over `4.021 ms` / `686.75 GB/s` (report exact GB/s and % of 864 GB/s).

---

## T7 — Diagnose K1 H200 14% Bandwidth Ceiling & Fix Calder `Python.h`

**Goal:** Explain why K1 `quant_i8` hits only `681–684 GB/s` (~14% of 4.8 TB/s) on Calder H200 (`1427560`), and capture valid H200 `torch.compile` baselines + the 3 missing sanitizers (`racecheck`, `initcheck`, `synccheck`).  
**Complexity:** Medium (requires Calder H200 access).

### Exact Diagnostic Hypotheses (`crates/branchrt-kernels/cuda/kv_gather_scatter.cu:522-635`)
1. **Low MLP per lane:** `load4_contiguous` loads only `ushort4` (8 B/lane = 4 `fp16` elems) before stalling on `isnan/isinf` + 2×`__any_sync` + 5×`__shfl_xor_sync` + `1.0f/scale` + 4×`rintf` + 4 B `uint32_t` store.
2. **Timer artifact:** `verify_k1_spark.py:497-505` calls `torch.cuda.synchronize()` *inside* `_time_cuda_events`, charging full launch+drain latency on fast H200 kernels.
3. **Runtime dtype/alignment branches** inside hot loop + `64-bit div/mod` (L573–577).
4. **Reverse slot order** `ds = arange(B-1, -1, -1)` (`verify_k1_spark.py:629, 723`) hurting write-combining.
5. **Unchecked `USE_PTRS` alignment:** `is_aligned_16(nullptr)` passes trivially at L1085–1088.

### Exact Diagnostic Commands (Calder H200)
```bash
# 1. Compile with ptxas register/spill report
nvcc -arch=sm_90 -O3 -lineinfo -Xptxas=-v -std=c++17 -shared -Xcompiler -fPIC \
  crates/branchrt-kernels/cuda/kv_gather_scatter.cu \
  -o crates/branchrt-kernels/build/libkv_gather_scatter.so

# 2. Nsight Compute SOL / occupancy / regs for quant_i8 fast path
ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread \
  --kernel-name regex:k_quant_i8_sym_g128_fast \
  --launch-skip 5 --launch-count 1 \
  python3 crates/branchrt-kernels/verify_k1_spark.py \
  --so crates/branchrt-kernels/build/libkv_gather_scatter.so --bench \
  --out-json results/crossarch/calder-h200_k1_diag.json
```
- Also switch Calder's Slurm script (`integrations/cluster/calder_kernel_validate.sbatch`) to a Python env with `Python.h` (matching `torch 2.11` if available, to match Aire/GB10) and run `racecheck`, `initcheck`, `synccheck` on all 3 kernels.

### Acceptance Gate
- Root cause documented in `reports/crossarch/calder-h200-diag.md` with exact `ncu` DRAM %, L2 hit rate, active warps, and regs/thread.
- All 5 K1 `torch.compile` baselines succeed (exit code 0) on H200, and 4/4 sanitizers pass on H200.

---

## T8 — Stage 1B: Real JEPA Checkpoint Adapter & Contract Tests

**Goal:** Move beyond synthetic microbenchmarks (`bench_kv_vs_dense.py`) to a verified real-checkpoint rollout test.  
**Complexity:** Medium–Large (requires DGX Spark or GPU with cached checkpoint).

### Current Gaps (`integrations/vjepa2_ac/`)
- `jepa_wm_droid.pth.tar` is a 12-layer AdaLN-Zero predictor (`228.8M` params, `FP32`, no encoder/state/extrinsics projections) — **not** 24-layer `V-JEPA 2-AC`.
- `VJEPA2_AC_TOKEN_CONTRACT.md` §3 references `bench_kv_vs_dense_gb10.json` and `reports/gate1bc/STATUS.md`, neither present locally.
- Zero pytest unit/contract tests exist in `integrations/vjepa2_ac/`.

### Minimal Concrete Steps
1. Sync `bench_kv_vs_dense_gb10.json` from Spark if it already exists, or re-run `bench_kv_vs_dense.py` and archive output.
2. Add `integrations/vjepa2_ac/tests/test_token_contract.py` verifying `StateSchema::vjepa2_ac` rejects `exact_page_aligned=true` for `258`/`259` tokens and accepts `padded_tokens_per_unit=272`.
3. Build minimal adapter + rollout runner for cached `jepa_wm_droid.pth.tar` (or real `V-JEPA 2-AC` / `LeWM PushT`) measuring both numerical parity (`max|Δscore|`, cosine) and decision invariance (`top-1 flips`).

### Acceptance Gate
- `python -m pytest integrations/vjepa2_ac/tests -q` green.
- Archived real-checkpoint rollout JSON under `reports/stage1b/` with exact parity & flip counts.

---

## T9 — Stage 1C: Cosmos3-Edge / Cosmos3-Nano Adapter & Leakage Test

**Goal:** Exercise all 6 `StateSchema` roles (`und_text_kv`, `gen_clean_kv`, `active_noisy_chunk`, `rng_state`, `scheduler_step`, `vae_conv_state`) with automated cross-branch leakage tests.  
**Complexity:** Medium–Large (requires DGX Spark).

### Current Gaps (`integrations/cosmos3/`)
- `snapshot_probe.py` verified 1-layer UND KV (`max_abs_diff = 0.0`) + FP32 `mrope` + `AutoencoderKLWan` streaming caches (`448 MiB` / `1.327 GiB`), and noted `Cosmos3-Edge-Policy-DROID` (`8.54 GiB`) is cached as a smaller full-weight test candidate than `Cosmos3-Nano` (`32.498 GiB`).
- `diffusers 0.39.0` `forward()` has no `past_key_values` argument.
- Zero pytest tests exist in `integrations/cosmos3/`.

### Minimal Concrete Steps
1. Wrap `Cosmos3AttnProcessor` to accept an optional immutable `und_text_kv` cache (and optional causal `gen_clean_kv`).
2. Run a full-weight branch-fork test on **`Cosmos3-Edge-Policy-DROID` (`8.54 GiB`)** first (leaving full 36-layer `Cosmos3-Nano` load if memory allows).
3. Add `integrations/cosmos3/tests/test_branch_isolation.py` verifying:
   - Deterministic Philox RNG replay parity.
   - Zero cross-branch leakage of `active_noisy_chunk` and `vae_conv_state` (including `"Rep"` vs `None` sentinel preservation).
   - Exact schema validation rejecting `ActiveNoisyChunk` marked `read_only_after_init` or `SharePlusAppendPaged`.

### Acceptance Gate
- `python -m pytest integrations/cosmos3/tests -q` green.
- Archived probe JSON under `reports/stage1c/`.

---

## Notes for Later (Do Not Start Until T1–T9 Are Done)
- **Isambard GH200 validation:** blocked until logins reopen on **2027-01-05**.
- **Stage 2B (conformal branch-and-verify):** start only after Stage 1B/1C real-checkpoint baselines exist.
- **Stage 3 (public Hub / PyPI release):** requires explicit human approval and clean-env install smoke tests.


## Execution Status Addendum (2026-12-29 UTC)

- **CI & HF Kernels Build:** `BranchRT CI` (`52486882670`) passed all 6 jobs including Linux & Windows `Maturin wheel` native tests; `HF Kernel Build (branchrt_kv_gather)` (`52488061734` on `8908a7b`) **PASSED** `kernel-builder build (upload=false)` + upstream base64 metadata verification.
- **T5 & T6 (GB10 Verified, Uncommitted Locally):** `axial_rope_kv.cu` (`12.001 ms / 230.11 GB/s`, 7/7 parity, 4/4 sanitizers) and `traj_risk_reduce.cu` (`10.125 ms / 252.42 GB/s`, `0.998×` vs `torch.compile`, 11/11 parity, 4/4 sanitizers) verified on DGX Spark (`gb10_*_vec*.json`). Aire L40S and Calder H200 cluster re-runs remain pending explicit Slurm confirmation.
- **T7 Prep (`reports/crossarch/calder-h200-diag.md`):** Spark `ncu` hit driver `RmProfilingAdminOnly: 1` (`ERR_NVGPUCTRPERM`); `nvcc -Xptxas=-v` verified `0` register spills (`36–40` regs) and isolated H200's quant-vs-dequant throughput gap (`681 GB/s` vs `2,531–2,572 GB/s`). Calder re-run with `Python.h` dev headers + remaining sanitizers remains pending cluster confirmation.
- **T8 & T9 (Stage 1B/1C Real-Checkpoint Gates Green, Uncommitted Locally):** Token contract & branch-isolation suites (`12/12` local + `12/12` Spark) and `--self-test` JSONs (`reports/gate1bc/gb10_{jepa,cosmos3}_selftest.json`) verified. T8 archived `reports/stage1b/gb10_jepa_real_rollout.json`: exact `176`-tensor / `228,835,328`-parameter real checkpoint structure, deterministic FP32/BF16 repeatability, identical-action bitwise equality, and BF16/FP32 top-1 plus full top-3 elite-set agreement. T9 archived `reports/stage1c/gb10_cosmos3_real_probe_diffusers044_overlay.json`: Cosmos3-Edge `28/28` patched layers, exact `549/549` checkpoint/model key coverage, `0` meta tensors, and `semantic_checkpoint_validation_complete = true` using the reproducible non-mutating diffusers `0.44.0` overlay (`integrations/cosmos3/install_diffusers044_overlay.sh` + exact 42-package lock). Scope boundary: generation quality and full 36-layer Cosmos3-Nano runtime loading remain later-stage work, not blockers to the stated T8/T9 acceptance gates.
