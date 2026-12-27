# BranchRT Gate-0 Bottleneck Spec

- **Status:** Gate-0 Spec (read-only analysis; **no GPU jobs run**, **no project repo edits**).
- **Date:** 2026-12-25 (`Europe/London`)
- **Scope:** Separate already-eliminated host/harness mistakes from true post-`keep_gpu` GPU bottlenecks across RoboJEPA (22M, 1B), LeWM PushT, and GeoSurg/spatial ops; define the exact `nsys`/`ncu` profiling protocol and numeric **GO/NO-GO** gates across **GB10 (`sm_121`)**, **H200 (`sm_90`)**, and **L40S (`sm_89`)** (with **GH200 (`sm_90`)** as the measured baseline).
- **Hard Contract:** Decision invariance — `0/20` top-1 flips and `20/20` elite-20 overlap on fixed-action scoring (score Δ ≤ `1e-5` fp16-autocast tolerance); no FP32→FP16 reduction accumulation changes or precision drops (FP8/NVFP4) until separately gated for task success.

---

## 1. Evidence Inventory & Missing Artifacts

| Workload | Primary Evidence Read | Hardware / Regime | Gate-0 Coverage |
|---|---|---|---|
| **RoboJEPA 22M** (`cooldown_22m_150k`) | `isambard/rankability/results/t0_speed/README.md`, `keyavg_ep0_c2.txt`, `step_timing.csv`, `cem_timing.csv`, `inv_7958400/compare_128x8_vs_512.json`, `inv_7959104/results.jsonl`, `t0_memory/invariance_22m.json`, `world_model.py`, `modules.py` | GH200 96 GB (95.00 GiB usable), fp16 autocast, `TurnOnMicrowave`, 2 cams, 1024 cands | `torch.profiler` on **pre-`keep_gpu` `128×8`** only; **no post-`keep_gpu` `B=512` `nsys`/`ncu`** yet |
| **RoboJEPA 1B** (`cooldown_1b_150k`) | `isambard/rankability/results/t0_memory/README.md`, `profile_1b_s128_base.json`, `profile_1b_s128_expand.json`, `profile_1b_s64_expand.json`, `killtest_1b_64x16.json`, `invariance_1b.json` | GH200 96 GB, eager, fp16 autocast, `use_activation_checkpointing=True`, 40 layers, `kv=0.367 GiB/cand` | Memory + wall-time kill test **done**; **no kernel trace (`nsys`/`ncu`/`keyavg`)** yet |
| **LeWM PushT** (M3.3 / E4) | `isambard/lewm/runs/pusht_baseline/pusht_baseline_summary.json`, `pusht_results.txt`, `pusht_dg/PUSHT_DG_RESULTS_2026-12-04.md`, `determinism_probe.json`, `runs/checkpoints/lewm/config.json` | Eval only: `pusht/lewm` **96.0% (48/50)** in **113.66 s** (2.27 s/ep); `random` **0.0%** in **7.00 s**; restore/repeat diff `0.0` | **INCOMPLETE** — no GPU trace, VRAM, or batch-size profile (note: `checkpoints/lewm/config.json` has `input_dim=35`, a DROID config) |
| **GeoSurg / spatial ops** | Repo search across `D:\Projects\world_models_interpra` (excl. `.sync_tmp`, `.venv_pusht`, `_to_delete`) | No result/profile files found | **INCOMPLETE** — missing representative workload artifact; do not synthesize numbers |

> **Forensic Reconciliation vs. `t0_speed/README.md` (measured facts, no guesswork):**
> 1. **Feature tensor dtype/size:** `t0_speed/README.md` writes `features = [128,1,2,15,20,1664] fp32 ≈ 255 MB`. Exact byte math gives **255.59 MB (243.75 MiB) in fp16** (487.50 MiB in fp32), and `255.59 MB / 54.431 ms = 4.70 GB/s`, matching the README's `~4.8 GB/s` pageable DtoH rate.
> 2. **Flat `keyavg` double-counting:** `keyavg_ep0_c2.txt` reports `Self CUDA total = 116.053 s`, mixing op-level rows (`aten::*`, sum 114.722 s) and leaf GPU kernel/memcpy rows (sum 115.364 s). README quoted flash-attn `~5.7 s (~4.9%)`; the non-double-counted `pytorch_flash::flash_fwd_kernel` leaf total is **3.636 s** (**3.13%** of 116.053 s; **12.3%** of 29.508 s non-DtoH CUDA), matching the sum of the 4 `aten::_flash_attention_forward` KV-len buckets (`1204`: 0.533 s, `1806`: 0.793 s, `2408`: 1.026 s, `3010`: 1.285 s = **3.637 s**).
> 3. **Exact non-DtoH scaling & horizon decay:** `gs=2` (`profile_128x8_7957418`) had **480** `step_func` calls (`15×8×4`, i.e., `rollout=2, action_repeat=2`; 7 layers inferred from `3360/480=7`, matching `KV(B=1024)=65.84 GiB ≈ 66 GB` in `t0_memory/README.md`). `29.508 s / 480 = 61.5 ms/call` at `B=128`; `4× = 246 ms/call` at `B=512`, matching `keepgpu512_7958269` `gs=2` measured **250.9 ms/call** within 2%. Likewise `keepgpu512` `cem_s` fell `69.4 → 51.2 → 30.4 → 13.8 s` across `gs=0..3` because call counts fell `240 → 180 → 120 → 60` (`4 → 3 → 2 → 1` horizon steps; mean `287.3 / 282.5 / 250.9 / 224.2 ms/call`).

---

## 2. Eliminated Host/Harness Mistakes (Out of Scope for BranchRT Kernels)

Do **not** invest BranchRT kernel or custom-runtime engineering to fix problems already solved by configuration/hygiene:

| Item | Measured Cost (Pre-Fix) | Root Cause / Exact Site | Existing Fix & Measured Result | Remaining Caveat |
|---|---|---|---|---|
| **Pageable DtoH `features.cpu()` / `actions.cpu()`** | **86.545 s** (`74.57%` of 116.053 s Self CUDA; `aten::copy_` `[128,1,2,15,20,1664]` = **87.261 s**, `75.19%`), 1,590 × 54.43 ms (~4.70 GB/s); CPU `cudaMemcpyAsync` **88.756 s** + `cudaStreamSynchronize` **8.432 s** | `robo_jepa/app/robo_jepa/world_model.py:934,946,963-964` | `T0_KEEP_GPU=1` (`world_model_instr.py:961-966`). Combined w/ `T0_CHUNK=512`: `227.3 → 69.4 s`, `165.5 → 51.2 s` (**3.2–3.3×** in-env, job `7958269`). | Must be kept enabled on **1B** (per-step feature tensor matches/scales with model; planner must stay GPU-resident). |
| **Per-batch `gc.collect()`** | **~11% wall time** (`cem_timing.csv`: median 162.5 ms × 8 batches × 15 iters; 213.2 s across 480 rows incl. 135.1 s stall) | `mpc_utils.py` per-batch collection | `T0_CHUNK=512` (8→2 batches, once/iter): `227.3 → 93.5 s`, `165.5 → 75.0 s` (**2.2–2.4×**, job `7957898`; **2.5×** standalone median `264.3 → 106.5 s`). | Already fixed. |
| **Allocator fragmentation slack** | **10.8–11.2 GiB** reserved-but-unallocated on 1B `B=128` (`profile_1b_s128_base.json`) | Default PyTorch caching allocator | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` drops slack to **0.14–0.16 GiB** (`profile_1b_s128_expand.json`). | **Hygiene only** — 1B `B=128` still OOMs at 92.80 GiB alloc. |
| **Small-batch candidate fragmentation** | `128×8` launch/stall overhead (`90–430 ms` bimodal/call) | `samples=128, num_batches=8` | `512×2` (22M) / `64×16` (1B): decision invariance **0/20** flips, **20/20** elite-20 overlap in fixed-action scoring (`≤8.9e-8` 22M, `≤1.2e-7` 1B); **18/20** final top-1 identical in live 15-iter CEM (2 tie flips, max L2 `0.031`). | `chunk=1024` OOMs on 22M (`92.75/95 GiB`). |
| **Host-side `compute_new_pose()` sync** *(residual host bug — still unfixed!)* | **Not yet isolated** post-`keep_gpu` (baseline `HtoD` = **453 ms** / 14,790 calls; `scipy.spatial.transform.Rotation` loop on CPU) | `world_model.py:85,124-159` (`@torch.compiler.disable`, `.cpu().numpy()`) | **Not yet fixed.** | Breaks CUDA Graphs / `torch.compile` and triggers implicit syncs every step. Fix in PyTorch (vectorized GPU SO(3) / Euler update) before any graph capture or runtime work. |
| **Naive `torch.compile` on `transition_model`** | Negative result: `reduce-overhead` crashes (ring-buffer overwrite; `generation_cloning` OOM ~95 GiB); `max-autotune-no-cudagraphs` **105.6–117.9 s** vs 106.5 s eager (`peak_mb=94,443` MB on 19/20 states) | `world_model.py:85` graph break + dynamic KV shapes + dynamic RoPE | Not adopted. | Re-test **only** after GPU-side pose update + precomputed RoPE + static ring KV cache. |

---

## 3. True Post-`keep_gpu` GPU Bottlenecks (BranchRT Candidate Surface)

### 3.1 Leaf Kernel Breakdown — 22M Post-DtoH Projection (`keyavg_ep0_c2.txt`, `B=128`, `gs=2`, 480 calls)

Non-DtoH total = `116.053 - 86.545 = 29.508 s` (`61.5 ms/call` at `B=128`; projects to `~246 ms/call` at `B=512`, measured `250.9 ms/call`). Top-80 leaf rows cover **28.819 s** (97.7%; 0.689 s tail):

| Rank | Leaf Kernel / Category | Time (s) | Share of 29.51 s | ms/call (B=128) | Regime / Roofline (GH200) | Mechanism (Verified in Source) |
|---:|---|---:|---:|---:|---|---|
| **1** | **`elementwise_kernel*` (unfused RoPE + strided copies + residual/bias/gelu)** | **18.775** | **63.6%** | **39.1** | **BW + launch-bound** (`884,298` `cudaLaunchKernel` calls, 7.48 s CPU) | Reconciles to op-level `aten::copy_` non-DtoH (`4.23+0.90 s`), `aten::add` (`3.89 s`), `aten::mul` (`3.35 s`), `aten::cat` non-CatArray (`3.75 s`), `aten::neg` (`0.97 s`), `aten::gelu` (`0.71 s`) = **17.80 s**. Source `modules.py:17-50,379-560`: `rotate_queries_or_keys` recomputes `arange`/`pow`/`einsum`/`sin`/`cos`/`repeat`/`unbind`/`stack`/`flatten` **every layer & step** across 4 axes (d,h,w,v) for Q and K! (`aten::arange` = **223.7k** calls, `einsum` = **69.1k**, `pow` = **100.8k**, `stack` = **33.6k**). |
| **2** | **`flash_fwd_kernel` (FlashAttention fwd, 4 KV lens: 1204–3010)** | **3.636** | **12.3%** | **7.6** | **Compute-bound** on GH200/H200: **300–311 TFLOP/s** (30–31% peak), AI = **401–502 FLOP/B** | `Q=602, Hq=Hkv=4, D=128`; shared `ctx=2` prefix (`1204` tokens) re-read by all `B` candidates on every layer & step. |
| **3** | **`nvjet_sm90_*` GEMMs (`fc1/fc2/qkv/proj/in/out`)** | **2.905** | **9.8%** | **6.1** | **TC compute-bound** on GH200/H200: **532–688 TFLOP/s** (54–70% peak), AI = **255–407 FLOP/B** | `M = B×602` (`77,056` at `B=128`), `K,N ∈ {512,1536,1664,2048}`. Already vendor-tuned (`nvjet`). Exclude from custom kernels under precision invariance. |
| **4** | **`quack` CUTLASS RMSNorm (`_fused_rms_norm_cutedsl_2`)** | **1.217** | **4.1%** | **2.5** | Likely BW-bound (verify in `ncu`) | Already fused CuTeDSL kernel; 13,920 calls (`[128,602,512]` and `[128,4,602,128]`). Low ceiling unless fused with residual add. |
| **5** | **`CatArrayBatchedCopy` (KV & RoPE concats)** | **0.957** | **3.2%** | **2.0** | **BW-bound** (op-level `aten::cat` = **4.711 s**, 125,600 calls) | `modules.py:508-512,545-550` (concat Q/K rotated slabs + extra tokens) and `modules.py:837-864,941-959` (KV cache `torch.cat`). |
| **6** | **`vectorized_gather_kernel` (KV rolling shift)** | **0.711** | **2.4%** | **1.5** | **BW-bound** (6,720 calls on `[76800..384000,128]`) | `modules.py:869-885`: `self.keys[layer] = self.keys[layer][:, :, roll_index]` allocates & copies the entire KV cache every layer once full! |
| **7** | **`HtoD` + `native_layer_norm` + tail** | **1.307** | **4.4%** | **2.7** | Mixed (incl. host pose roundtrip) | `HtoD` 0.453 s, `native_layer_norm` 0.165 s, tail 0.689 s. |

> **Critical correction to prior assumption:** `t0_speed/README.md` concluded residual `~272 ms/call` at `B=512` is "genuine forward compute (flash attn over growing KV + gemms)." The non-double-counted trace contradicts this: **FlashAttn + GEMM = only 22.2% (`6.54 / 29.51 s`)** of post-DtoH CUDA time at `B=128`; **~69% (`20.44 s`)** is unfused `elementwise_kernel*` + `CatArray` + `vectorized_gather` (and `aten::copy_` KV/head copies alone hit **4.233 s** at only **1.38–1.53 TB/s** effective R+W BW = **35–38%** of GH200's 4.0 TB/s HBM3 peak!). Post-`keep_gpu` `B=512` `ncu`/`nsys` must verify whether this 69% share holds once `B=512` saturates SMs.

### 3.2 Memory Capacity & Cloning Wall (Proven on GH200)

| Model | Per-Cand KV (fp16) | `B=1024` KV Alone | Observed Peak (Naive `repeat` + Roll Copy) | Exact Root Cause |
|---|---:|---:|---|---|
| **22M** (L=7 inf.) | **0.0643 GiB** | **65.8 GiB** | `B=512`: **58.1 GiB**; `B=1024`: **OOM** (92.75/95 GiB) | `world_model.py:274-295` duplicates `ctx=2` prefix across every candidate; `modules.py:869-885` allocates a **+1× KV transient** on cache fill (`roll_index` gather) while `rep` pins old tensors. |
| **1B** (L=40 meas.) | **0.3674 GiB** | **376.2 GiB** | `B=64`: **54.33 GiB** alloc / **55.62 GiB** resv; `B=128`: **OOM** (92.80 GiB alloc w/ `expandable_segments`) | Same path (`after_repeat` 28.59 GiB → `rollout_h3` jumps to **52.35 GiB** at `B=64`, confirming exact `+1× KV` transient). **Wall-time:** `1643–1647 s`/call (2,400 × **0.686 s**; ~13.7 GPU-h per 30-step ep). |

**Explicit `repeat()` vs. Roll Transient:** On 22M (`keepgpu512_7958269`), explicit `WorldModelState.repeat(512)` (`clone_s`) costs only **0.230 s** total over 120 chunks (med 0.4 ms, max 63.6 ms). On 1B at `B=64` (23.5 GiB KV), a *single* full-cache R+W copy costs **≥12.6 ms** (GH200 4.0 TB/s), **≥58.4 ms** (L40S 864 GB/s), **≥185.0 ms** (GB10 273 GB/s) — modest vs 686 ms *once per chunk*, **fatal when multiplied by per-layer `roll_index`/`torch.cat` copies** or on L40S/GB10!

---

## 4. Target-Hardware Roofline Matrix (Why Priorities Flip by GPU)

| GPU | Arch | Memory / Capacity | BW | Dense FP16 TC | Ridge (FLOP/B) | 22M GEMM Regime (AI 255–407) | 22M FlashAttn Regime (AI 401–502) | 1B `B=64` Fit (Naive / Ring+SharedCtx2) |
|---|---|---|---:|---:|---:|---|---|---|
| **GB10** (DGX Spark) | `sm_121` | **128 GB** LPDDR5x Unified* | **273 GB/s** | ~150 TFLOP/s† | **~549** | **BW-bound** | **BW-bound** | **53.9 / 24.6 GiB** (tight w/ OS pool) |
| **L40S** (AIRE) | `sm_89` | **48 GB** GDDR6 ECC | **864 GB/s** | 362 TFLOP/s | **419** | **BW-bound / ridge** | **Compute-bound** (`KV≥1806`) | **53.9 (OOM) / 24.6 GiB (FITS!)** |
| **GH200** (Isambard, baseline) | `sm_90` | **96 GB** HBM3 | **4.0 TB/s** | 990 TFLOP/s | **248** | **Compute-bound** | **Compute-bound** | **54.3 (PASS) / 24.6 GiB** |
| **H200** (Calder) | `sm_90` | **141 GB** HBM3e | **4.8 TB/s** | 989 TFLOP/s | **206** | **Compute-bound** | **Compute-bound** | **54.3 / 24.6 GiB** (`B=128` fits: 42.2 GiB ring) |

\*GB10 shares LPDDR5x with host OS/CPU; keep ≥20–25 GiB headroom (no discrete VRAM pool). †Third-party dense FP16 estimate (NVIDIA headlines 1 PFLOP sparse FP4); **measure actual dense FP16 TC & STREAM BW on target GB10 during Gate-0**.  
**Architectural trap on `sm_121`:** GB10 is *not* datacenter Blackwell (`sm_100`): **no `tcgen05`, no TMEM, no WGMMA, no DSMEM/clusters**, 99 KB smem/block, 128 KB smem/SM, 48 warps/SM, `mma.sync` only. Compile with `-arch=sm_121a` (or `sm_121f` for dense FP8/FP4), `TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas`, `TORCH_CUDA_ARCH_LIST="12.1+PTX"`, never `TRITON_OVERRIDE_ARCH=sm90`; FP4 block-scale (`kind::mxf4nvf4`, PTX 9.1) requires driver ≥590.

---

## 5. Exact Gate-0 `nsys` / `ncu` Profiling Plan

**Pre-conditions (run before any custom kernel):**
1. Warm up 2 iterations; lock clocks / verify GPU idle (`nvidia-smi` + `dgx-monitor` unified-memory check on GB10).
2. Enable `T0_KEEP_GPU=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, fixed `seed=1234`, and `TORCH_CUDA_ARCH_LIST` matched to each GPU.
3. Capture **three regimes** (skip GeoSurg until a runnable entry point/dataset is supplied):
   - **R1 (22M, primary):** `B=512` (and `B=128` for direct delta vs `keyavg_ep0_c2.txt`), `rollout=5, action_repeat=2`, 1 full CEM iter after warmup (with `nvtx` ranges: `cem_repeat`, `wm_step_h{0..4}_r{0,1}`, `kv_update`, `rope`, `attn`, `mlp`, `compute_new_pose`, `objective`).
   - **R2 (1B, critical path):** `B=64` on GH200/H200/GB10, `B=32` on L40S; 1 CEM iter (`rollout=5, action_repeat=2`) + capture `rollout_h3` cache-fill transition explicitly.
   - **R3 (LeWM PushT):** representative planning step (batch size used by `pusht/lewm` CEM; confirm exact PushT config, not DROID `input_dim=35`).
4. **Hardware-specific baseline calibration** (10 s microbench per GPU before reading rooflines): STREAM triad BW (`GB/s`), cuBLAS FP16 GEMM (`[B*602, 512]×[512, 2048]` TFLOP/s), and `torch.cuda.max_memory_allocated()`/`reserved()`.

**Commands (execute on target hosts when authorized; do NOT run here):**

```bash
# 1) Nsight Systems — end-to-end CEM iter, gap analysis, launches, DtoH/HtoD, CUDA Graph readiness
#    On Blackwell (GB10 sm_121): use --trace=cuda-hw,nvtx,osrt (verify driver support)
#    On Hopper/Ada (H200/GH200/L40S): --trace=cuda,nvtx,osrt,cublas
nsys profile \
  --trace=cuda-hw,nvtx,osrt \
  --cuda-graph-trace=graph \
  --sample=none --cpuctxsw=none \
  -o gate0_${MODEL}_${GPU}_B${B} \
  python <profile_driver.py> --iters 1 --warmup 2 --keep-gpu 1 --chunk ${B}

# Export kernel, memcpy, and NVTX summaries
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,nvtx_sum \
  --format csv gate0_${MODEL}_${GPU}_B${B}.nsys-rep > gate0_${MODEL}_${GPU}_B${B}_stats.csv

# 2) Nsight Compute — targeted top-10 kernels ONLY (never full-iter; use NVTX filter + launch skip)
#    Collect Roofline (SpeedOfLight), MemoryWorkloadAnalysis, ComputeWorkloadAnalysis, Occupancy, InstructionStats
ncu --set full \
  --nvtx --nvtx-include "wm_step_h3_r0/" \
  --kernel-name-base demangled \
  --kernel-name "regex:(elementwise_kernel|CatArray|vectorized_gather|flash_fwd_kernel|nvjet_|RMSNor)" \
  --launch-count 20 \
  --replay-mode range \
  -o gate0_${MODEL}_${GPU}_h3 \
  python <profile_driver.py> --iters 1 --warmup 2 --keep-gpu 1 --chunk ${B}

# 3) Targeted metrics CSV export for automated GO/NO-GO gating
ncu --import gate0_${MODEL}_${GPU}_h3.ncu-rep --csv --page raw \
  --metrics gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,l2_cache_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active,sass__inst_executed_register_spilling
```

**Required outputs per GPU × workload cell:**
- Non-overlapping GPU time census (`elementwise`, `RoPE`, `KV copy/cat/gather`, `flash_fwd`, `gemm`, `rmsnorm`, `DtoH`, `HtoD`, GPU idle gaps).
- Per-kernel achieved FLOP/s, HBM/LPDDR5x/GDDR6 GB/s, % SOL compute vs % SOL memory, occupancy, register spills, and L2 hit rate.
- `rollout_h3` peak-allocated / peak-reserved delta (`transient_bytes / kv_rep_bytes`) and explicit `cudaStreamSynchronize` / `compute_new_pose` host-gap duration.
- Cold vs. warm process regime numbers (per `warp-eval`: never report kernel-only time without end-to-end CEM wall time).

---

## 6. Numeric GO / NO-GO Gates for BranchRT Primitives

**Universal Prerequisite (Gate-0 Hygiene):** Fix `compute_new_pose()` host roundtrip (`world_model.py:124-159`) and verify `T0_KEEP_GPU=1` + `expandable_segments:True` **before** counting any primitive speedup. *Below **1.5×** end-to-end speedup (or **<10%** stage share ceiling, per `warp-eval` Gate F) = **NO-GO** for custom CUDA/Triton/Warp code.*

| BranchRT Primitive | Evidence Status | Numeric **GO** Gate (Proceed to Eng.) | **NO-GO / Pivot** Condition | Priority by GPU |
|---|---|---|---|---|
| **P1. Fused Static 4D RoPE (precomputed sin/cos table + single-pass rotary kernel)** | **STRONG LEAD** (22M `B=128`: `arange` 224k, `einsum` 69k, `pow` 101k, `stack` 33.6k, major driver of 18.78 s `elementwise*` + `CatArray`) | Combined RoPE-related leaf kernels + RoPE `aten::cat` + launch gaps **≥20%** of post-`keep_gpu` `wm.step` wall time in `nsys`, **AND** PyTorch table-cache + fused Triton/CUDA op projects **≥1.25×** step speedup alone (or ≥1.5× paired with P2) with `max|Δscore| ≤ 1e-5` | If precomputing `(sin, cos)` in plain PyTorch leaves `<10%` time in rotary math (i.e., `torch.compile` or 20-line cache matches custom kernel within 10%) → **NO-GO custom kernel; ship PyTorch cache only.** | **#1 on ALL GPUs** (highest ROI on GB10/L40S; launch-tax win on H200/GH200) |
| **P2. Zero-Copy Shared-Prefix Paged/Ring KV Cache (no `repeat` of `ctx=2`, in-place ring slot write, zero `roll_index` gather / `torch.cat`)** | **PROVEN CAPACITY WALL** (1B `B=128` OOM, 22M `B=1024` OOM, L40S 1B `B=64` OOM, `+1× KV` transient @ `h=3`, `gather` 0.71 s + `copy_` 4.23 s @ 35–38% BW) | **GO** if any of: (a) unlocks **≥2× larger feasible `B`** (e.g., 1B `B=64→128` on GH200/H200, `B=32→64` on L40S, 22M `B=512→1024` on GH200/H200/GB10), OR (b) `roll_index` + KV `copy_`/`cat` **≥10%** of post-`keep_gpu` `wm.step` time, OR (c) cuts peak VRAM by **≥35%** on target GPU (`54.3→≤35 GiB` on 1B `B=64`). | **NO-GO custom paged-KV allocator** if plain in-place Python ring buffer (`ptr = (ptr+1) % cache_len` w/ causal/slot mask in SDPA/FA) captures ≥90% of VRAM savings and cuts copy time to `<3%` of step. | **#1 memory gate on L40S & 1B H200/GH200; #1 BW+mem on GB10** |
| **P3. Prefix-Shared Tree/Branch Attention (cross-candidate shared `ctx=2` KV reads)** | **UNPROVEN** (22M `flash_fwd` = 12.3% of post-DtoH at `B=128`, 300–311 TFLOP/s; **1B unmeasured**) | **GO** only if post-P1/P2 `flash_fwd_kernel` is **≥30%** of `wm.step` wall time **AND** either (a) `dram__throughput ≥ 60% SOL` with `sm__pipe_tensor < 50% SOL` (BW-bound — expected on **GB10**), OR (b) **≥1.3×** isolated attention speedup at matched fp16 numerics (`max|Δscore| ≤ 1e-5`). | **NO-GO** on H200/GH200 if `flash_fwd` stays **compute-bound** (`AI > ridge`) and `<25%` of total step time, or if FlashAttention-2/3/cuDNN (`sdpa_cudnn`) already hits ≥70% of achievable TC ceiling. | **GB10 conditional GO**; **L40S test `KV=1204`**; **H200/GH200 likely NO-GO** unless `1B` is attention-dominated |
| **P4. Branch-Aware CUDA Graph Replay / Static Buffer Execution** | **BLOCKED** by `compute_new_pose()` CPU sync + dynamic KV-cache `roll_index`/`cat` + dynamic RoPE | After P1 + P2 + GPU pose update, **GO** if `nsys` shows **GPU idle / launch gaps ≥15%** of `wm.step` wall time OR CPU `cudaLaunchKernel` exceeds GPU step time on `B≤64` / LeWM PushT. Expect **≥1.25×** replay win over eager static path. | **NO-GO** if `cudaLaunchKernel` gaps `<5%` of step wall time (e.g., compute-saturated 1B `B=64` or 22M `B=512` on H200/GB10). | **Primary for LeWM PushT (tiny ViT)** & small-`B` RoboJEPA; low priority for big `B` |
| **P5. Custom Dense GEMM / MLP Kernels** | **SCREENED OUT (`warp-eval` Gate C)** — `nvjet` hits **532–688 TFLOP/s** (54–70% GH200 peak) at `M=B×602` | **GO** only if **precision change (FP8 / NVFP4)** is explicitly unlocked **AND** a separate decision-invariance gate passes (`0/20` top-1 flips or task-success Δ ≤1 pp), **AND** `nvjet` FP16 GEMM ≥35% of post-P1/P2 step time. | **Strict NO-GO** under exact fp16 invariance (vendor cuBLAS/cuBLASLt/CUTLASS already optimal). Note GB10 FP4 block-scale requires `sm_121a` + driver ≥590. | **NO-GO (all GPUs)** under current fp16 contract |
| **P6. Fused Residual-Add + RMSNorm / SwiGLU Epilogue** | **LOW** (`quack` CUTLASS RMSNorm = **4.1%** of 22M post-DtoH) | **GO** only if post-P1/P2 share rises to **≥15%** AND `dram__throughput ≥ 65% SOL`. | **NO-GO** while `<10%` of step time (`warp-eval` Gate F). | **Defer until post-P1/P2 re-profile** |
| **P7. NVIDIA Warp / Custom Spatial Ops (GeoSurg)** | **INCOMPLETE** (no profile or workload artifact in repo) | Supply runnable workload + representative data; run `warp-eval` stage 1–2 census; require **≥10%** stage share and **≥1.5×** end-to-end speedup over strongest PyTorch/CUDA incumbent. | **NO-GO / ABORT** if Gate A–F fires or workload remains missing. | **Blocked on input artifact** |

### Bottom-Line Gate-0 Sequencing
1. **Immediate (zero custom kernels):** Fix `compute_new_pose()` onto GPU, verify `T0_KEEP_GPU=1` + `expandable_segments:True`, and execute the **R1/R2/R3 `nsys` + `ncu` captures** above on GH200 (baseline), H200, L40S, and GB10.
2. **Highest-odds BranchRT engineering bets** (conditional on confirming shares post-`keep_gpu`): **P2 (ring + shared-prefix KV cache)** for **1B VRAM/capacity & L40S/GB10 feasibility** and **P1 (static precomputed/fused 4D RoPE)** for the **63.6% `elementwise*` + launch churn** exposed in `keyavg_ep0_c2.txt`.
3. **Explicitly do NOT start yet:** custom GEMMs (P5), custom RMSNorm (P6), prefix-shared FlashAttention kernels on H200 (P3), or Warp/GeoSurg kernels (P7) until post-P1/P2 re-profiling (or the GeoSurg artifact) clears the numeric gates above.
