# BranchRT Gate-0 Post-Fix `nsys` Breakdown (GB10 `sm_121`)

- **Date:** 2026-12-25 (`Europe/London`)
- **Host / Toolchain:** `spark-1240` (`spark-1240-tailscale`), `NVIDIA GB10` (`sm_121`, 48 SMs, 24.0 MiB L2, 121.69 GiB unified), driver `580.173.02`, CUDA `13.0.88`, **`cuda-cccl-13-0 13.0.85-1` (pre-3.3.0; no `cub::DeviceSegmentedTopK`)**, `Nsight Systems 2025.3.2.474`, `torch 2.11.0+cu130`, `perf_event_paranoid=4`.
- **Attention backend note:** `flash_attn` Python package is **NOT installed** in `~/aimsenv`, **but PyTorch 2.11's built-in FlashAttention-2 SDPA kernel (`pytorch_flash::flash_fwd_kernel`) dispatched natively on `sm_121`** in both RoboJEPA and LeWM traces.
- **Capture:** `nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi` (**64.7 s** runtime, `107.57 GiB` free at exit, `.nsys-rep` **5.7 MB**, `.sqlite` **15 MB** — both <50 MB, retained on Spark).
- **Artifacts:** [postfix_rollout_nsys.py](postfix_rollout_nsys.py) | [postfix_rollout_results.json](postfix_rollout_results.json) | [postfix_per_range_summary.json](postfix_per_range_summary.json) | [postfix_nvtx_sum.csv](postfix_nvtx_sum.csv) | [postfix_kern_sum.csv](postfix_kern_sum.csv) | [postfix_mem_sum.csv](postfix_mem_sum.csv) | [postfix_api_sum.csv](postfix_api_sum.csv).

---

## 1. RoboJEPA-22M Mode A vs Mode B vs Mode B2 (`L=7, d=512, Hq=Hkv=4, D=128, S=602, T_kv=8, fp16`)

*`features.cpu()` pageable DtoH (~74.6% in original `t0_speed` baseline) is already eliminated by `T0_KEEP_GPU=1` and excluded from all three modes.*

### End-to-End Per-Step Wall Time & Transient Memory

| Batch | **Mode A: Unfixed** (CPU `scipy` pose + dynamic RoPE + `roll_index` KV) | **Mode B: Pure-Python Fixed** (GPU pose + cached full-K RoPE + ring KV) | **Mode B2: Fixed + Pre-Rotated K** (rotates `S=602` once before ring write) | Speedup B / A | Speedup B2 / A |
|---|---:|---:|---:|---:|---:|
| **`B=128`** (`8.23 GiB` KV) | **767.19 ms** (IQR 3.64), +3.64 GiB* | **548.17 ms** (IQR 3.15), +2.90 GiB | **329.35 ms** (IQR 2.73), +1.22 GiB | **1.40×** | **2.33×** (**1.66×** vs B) |
| **`B=256`** (`16.46 GiB` KV) | **1513.07 ms** (IQR 4.46), +7.24 GiB* | **1072.61 ms** (IQR 1.77), +5.77 GiB | **637.07 ms** (IQR 0.52), +2.39 GiB | **1.41×** | **2.38×** (**1.68×** vs B) |

*\*Transient note: the synthetic loop frees `rk, rv` per layer (`del rk, rv`), capping peak transient at 1 layer + RoPE intermediates (`3.64 GiB` at `B=128`); when real `world_model.py` pins all `L=7` layers across the rollout step, the Mode A KV transient is full **`8.23 GiB`** (`16.46 GiB` at `B=256`, **`23.59 GiB`** at 1B `B=64`).*

### Exact NVTX GPU-Projected Breakdown (`B=128`, 5 Captured Steps — SQLite Correlation)

| NVTX Stage | **Mode A** (`3,801.2 ms` GPU, **9,140** launches) | **Mode B** (`2,734.7 ms` GPU, **1,975** launches) | **Mode B2** (`1,635.6 ms` GPU, **1,975** launches) | Mode A→B2 Δ |
|---|---:|---:|---:|---:|
| **`rope`** | **415.2 ms/step (54.6%)** — 1,554 launches/step | **283.1 ms/step (51.8%)** — 84 launches/step | **63.2 ms/step (19.3%)** — 84 launches/step | **6.57×** (`-352 ms`) |
| **`attn`** (`norm1`+`qkv`+SDPA+`proj`) | 143.5 ms/step (18.9%) — 119 launches/step | 143.0 ms/step (26.1%) — 112 launches/step | 142.1 ms/step (43.4%) — 112 launches/step | `1.01×` (`flash_fwd` = 66.1 ms / 20.2%) |
| **`mlp`** (`norm2`+`fc1`+GELU+`fc2`) | 107.5 ms/step (14.1%) — 112 launches/step | 108.7 ms/step (19.9%) — 112 launches/step | 109.8 ms/step (33.6%) — 112 launches/step | `0.98×` |
| **`kv_update`** | **94.0 ms/step (12.4%)** — 42 launches/step | **12.0 ms/step (2.2%)** — 14 launches/step | **12.0 ms/step (3.7%)** — 14 launches/step | **7.85×** (`-82 ms`) |
| **`pose_update`** | 0.01 ms GPU / **5.78 ms host** (0.8%) | 0.12 ms GPU / **0.68 ms host** (0.1%) | 0.11 ms GPU / **0.69 ms host** (0.2%) | **8.4×** host (`B=128`) |

> **Two honest measurement caveats caught in the trace:**
> 1. **Unfused `nn.RMSNorm` artifact:** PyTorch warned `Mismatch dtype between input (fp16) and weight (fp32), Cannot dispatch to fused implementation`. That inflated `attn`/`mlp` with `pow_tensor_scalar` (`19.2 ms/step`, 5.9% of B2) + `reduce_kernel<MeanOps>` (`9.9 ms/step`, 3.0%) + cast copies (~`14–18 ms/step`, ~`43–47 ms/step` total vs RoboJEPA's fused `_fused_rms_norm_cutedsl_2`). Subtracting that artifact, true Mode B2 step time is **`~283–290 ms/step`**, making **residual `rope` ≈ `22%`** and **`rope + kv_update` ≈ `26%`!**
> 2. **RoPE `fp16` precision parity:** `rope_mode_a_uncached` vs `CachedAxialRoPE4D` showed **`q_max_abs_diff = 0.0107`**, **`k_max_abs_diff = 0.0137`** because `modules.py:22` computes `10000**omega`, `sin`, `cos` in **`fp16`** when `x.dtype==fp16`, whereas the cached table computes in **`fp32`** before casting to `fp16`! Pre-rotating `K` before cache write (Mode B2) is valid because `modules.py` `key_start[layer]` preserves absolute frame IDs (`t_abs`), but must pass `0/20` top-1 flips against the checkpoint baseline before merging.
> 3. **Why `B2_prerot` eager `rope` still burns `63.2 ms/step`:** `CachedAxialRoPE4D._apply_rot` launches 6 separate elementwise kernels (`view/stack/flatten/mul/mul/add`) × 2 (Q, K) × 7 layers = **84 launches/step**, reading/writing `[128,4,602,128]` (`78.9 MB`/tensor, `1.10 GB` Q+K across 7 layers) multiple times. Single-pass fused RoPE theoretical floor = `2 × 1.10 GB / 231.9 GB/s` = **`9.5 ms/step` (`6.6×` kernel speedup)**!

### Top GPU Kernels in Mode B2 (`RJ22M_B128_B2_prerot`, per step)

| Kernel (abbreviated) | ms/step | Share | Calls/step | Stage / Notes |
|---|---:|---:|---:|---|
| `pytorch_flash::flash_fwd_kernel<128, 128, 64, ...>` | **66.14** | **20.2%** | 7 | PyTorch built-in SDPA FA2 (`sm_121`) |
| `cutlass::Kernel2<...f16_s16816gemm...128x256_32x3>` | **57.18** | **17.5%** | 28 | Dense FP16 GEMMs (`qkv`, `proj`, `fc1`, `fc2`) |
| `elementwise_kernel<128,2,...>` (`BinaryFunctor`) | 37.39 | 11.4% | 60 | Unfused norm/broadcast/RoPE elementwise |
| `elementwise_kernel<128,4,...>` (`direct_copy`) | 33.06 | 10.1% | 42 | Eager RoPE `stack`/layout copies |
| `elementwise_kernel<128,4,...>` (`BinaryFunctor`) | 19.69 | 6.0% | 28 | Eager RoPE `x*cos`, `y*sin` |
| `pow_tensor_scalar_kernel_impl` + `reduce_kernel<MeanOps>` | 29.12 | 8.9% | 28 | Synthetic unfused `nn.RMSNorm` artifact (see caveat 1) |
| `GeluCUDAKernelImpl` | 18.73 | 5.7% | 7 | MLP GELU |
| `float16_copy_kernel_cuda` | 14.92 | 4.6% | 70 | Includes in-place KV slot copies (`12.0 ms/step`) |

---

## 2. K2 (`objective_rank` / `traj_risk_reduce`) & K3 (`seg_topk` / `segmented_topk_select`)

### K2 — Goal Scoring & Scalar Ensemble Risk

| Config | Median (ms) | Transient VRAM | Eff. Read BW | Share of Post-Fix 22M CEM Iter (~25.5 s @ `B=256×4×10`)* |
|---|---:|---:|---:|---:|
| **`rj22m_H1_B1024_L1`** (`z=1.90 GiB` fp16 → fp32 L1) | **101.38** (IQR 0.82) | **+7.62 GiB** | **20.2 GB/s** (8.7% peak!) | **0.4%** |
| **`rj22m_H5_B1024_L1`** (`z=9.52 GiB` fp16 → fp32 L1) | **509.75** (IQR 1.05) | **+38.09 GiB** | **20.1 GB/s** (8.7% peak!) | **2.0%** *(but **`+38.1 GiB` VRAM spike!**)* |
| `ens_M1_B1024_H5` (scalar fp32) | 0.056 GPU / 0.066 wall | ~0 | launch-bound (8 kerns) | **<0.01%** |
| `ens_M4_B1024_H5` (scalar fp32) | 0.056 GPU / 0.066 wall | ~0 | launch-bound (8 kerns) | **<0.01%** |
| `ens_M4_B4096_H32` (scalar fp32) | 0.056 GPU / 0.065 wall | ~0 | launch-bound (8 kerns) | **<0.01%** |

*\*Mode B2 `B=256` (`637.1 ms × 40 calls = 25.48 s/iter`). `nsys` top kernels for `H=1` L1: `AbsFunctor<float>` **35.6%**, fp16→fp32 `direct_copy_kernel` **27.2%**, `(z-g)` subtract **19.7%**, `MeanOps` **17.5%** — **`~11×` DRAM traffic amplification!** A single-pass fused `fp16→fp32 accum` kernel floor is `2.05 GB / 231.9 GB/s = 8.8 ms` (`H=1`) / **`44.1 ms` (`H=5`, `11.6×` speedup, `0 GiB` transient!)**.*

### K3 — Uniform & Ragged CSR Segmented Top-K (`K=20`, Spark CCCL `13.0.85` pre-3.3.0)

| Config | Variant | CUDA Event Med (ms) | Wall Med (ms) | Notes / `nsys` |
|---|---|---:|---:|---|
| `uniform_S1_N1024_K20` | `torch.topk` (RoboJEPA CEM) | **0.023** | 0.033 | `gatherTopK` 71% + `bitonicSortKVInPlace` 29% (**<0.001%** of CEM iter) |
| `uniform_S64_N1024_K20` | `torch.topk` | 0.031 | 0.040 | Launch-bound |
| `uniform_S1024_N1024_K20` | `torch.topk` | 0.144 | 0.152 | — |
| `ragged_S64` (len 64–2048) | `py_loop` (naive) | **1.032** | 1.042 | 128 launches/call (`3,840` over 30 calls) |
| `ragged_S64` | `padded_topk` | **0.034** | 0.044 | **30.4×** faster than `py_loop` |
| `ragged_S64` | `det_stable_argsort` | **0.045** | 0.054 | Deterministic tie-break proxy (`1.32×` slower than `padded_topk`) |
| `ragged_S1024` (len 64–2048) | `py_loop` (naive) | **16.197** | 16.212 | — |
| `ragged_S1024` | `padded_topk` | **0.174** | 0.184 | **93.1×** faster than `py_loop` |
| `ragged_S1024` | `det_stable_argsort` | **0.415** | 0.425 | **2.39×** slower than `padded_topk` (gap for custom K3 if `S≥1024` + det ties) |

---

## 3. LeWM PushT-Shaped Proxy (`depth=6, d=192, heads=16, d_h=64, mlp=2048, hist=3, K=300, H=5`)

- **Total per 5-step rollout:** **`13.349 ms`** CUDA event / **`13.360 ms`** wall (`12.49 ms` GPU in `nsys` across 25 rollouts = `312.2 ms` GPU vs `337.6 ms` host, **7.5% launch gap**).
- **Exact NVTX GPU shares:**
  - **`attn`**: **`72.5%`** (`9.06 ms/rollout`; `flash_fwd_kernel` alone = **`59.0%`**, `7.37 ms`)
  - **`mlp`**: **`27.1%`** (`3.39 ms/rollout`)
  - **`kv_update` (`torch.cat`)**: **`0.1%`** (`0.019 ms`)
  - **`objective_rank` (K2)**: **`0.1%`** (`0.009 ms`)
  - **`seg_topk` (K3)**: **`0.1%`** (`0.009 ms`)
- **99.6% dense `attn` + `mlp`** — textbook **NO-GO** for K1, K2, and K3 on LeWM PushT (`branchrt-rollout-profiling` §4).

---

## 4. Locked Gate-0 Verdicts (Post-Fix GB10 `nsys` Evidence)

| Primitive | Verdict | Exact Basis |
|---|---|---|
| **Residual `fused_axial_rope_kv_append`** *(promote from #4 Watch!)* | **GO (NEW #1 KERNEL on GB10)** | Even **after** pure-Python cached `fp32→fp16` 4D tables + pre-rotated K (`Mode B2`), eager PyTorch RoPE burns **`63.2 ms/step` (`19.3%` raw / `~22%` RMSNorm-adjusted)** over 84 launches/step (`6.6×` over `9.5 ms` single-pass floor). Fused with ring `kv_append` (`12.0 ms/step`), the seam is **`75.2 ms/step` (`23.0%` raw / `~26.5%` adjusted)** → `~15–18 ms/step` (**~4–5× seam speedup, ~1.21–1.25× whole-step speedup**), AND eliminates `modules.py:22` `fp16` trig error (`0.011–0.014` max diff). |
| **K1 `branch_kv_gather_scatter`** | **CONDITIONAL GO (Narrowed Scope)** | Pure-Python in-place ring slot alone slashes `kv_update` **`94.0 → 12.0 ms/step` (`7.85×`, 12.4% → 3.7%)** and drops `+1× KV` transient to `0`. **NO-GO** as standalone `identity` single-slot append. **GO** only for **(a) fusing with axial RoPE** (`fused_axial_rope_kv_append`), **(b) zero-copy shared-prefix `ctx=2` indirection**, **(c) optional `quant_i8_sym` codec**, or **(d) single-launch `L=40` fusion on 1B/H200**. |
| **K2 `traj_risk_reduce`** | **NO-GO on LeWM / Scalar Ens / 22M `H=1`; DEFER on time, CONDITIONAL GO only for VRAM-bound `H=5` latent scoring** | Wall share is **`0.1%` LeWM**, **`<0.01%` scalar ensemble (`56 µs`)**, **`0.4%` RoboJEPA `H=1`**, **`2.0%` RoboJEPA `H=5`**. *However*, eager `H=5` (`z=9.52 GiB`) spikes **`+38.09 GiB` transient** and reads at only **`20.1 GB/s`** (`509.7 ms` vs `44.1 ms` fused floor = **`11.6×` kernel win**). Check `torch.compile` fusion on the scorer first; promote `cutile-rs` K2 only if `H=5` full-grid latent scoring stays unchunked in VRAM-tight deployments (e.g. 48 GB L40S / 1B). |
| **K3 `segmented_topk_select`** | **NO-GO (v0.1 Uniform & LeWM) / DEFER (Ragged v0.2+)** | Uniform `S=1` (`23 µs`, `<0.001%`) and LeWM (`9 µs`, `0.1%`) fail Gate-0 trivially. Ragged `S=64..1024` beats Python loops **30–93×** via plain **`padded_topk` (`0.034–0.174 ms`)**. Spark CCCL `13.0.85` lacks `cub::DeviceSegmentedTopK`; defer custom K3 until continuous-batched ragged serving hits `S≥1024` with **mandatory deterministic tie-breaking** (closing the **`2.39×`** `det_stable_argsort` gap, `0.415 vs 0.174 ms`) — and benchmark vs CCCL 3.3.0 first. |
| **LeWM PushT (`K=300, H=5`)** | **NO-GO for K1/K2/K3** | **`99.6%`** dense `attn` (`72.5%`, `flash_fwd` `59.0%`) + `mlp` (`27.1%`). Only `7.5%` launch gap (minor CUDA-graph win). |

### Immediate Next Step
Verify `B2_prerot` + cached `fp32→fp16` RoPE + GPU `compute_new_pose()` invariance on the real RoboJEPA 22M checkpoint (`0/20` top-1 flips), **then prioritize `fused_axial_rope_kv_append` ahead of standalone K2/K3** — and replicate `nsys`/`ncu` on Calder (`H200 NVL`, `sm_90`) and Aire (`L40S`, `sm_89`) before locking multi-arch v0.1 releases.
