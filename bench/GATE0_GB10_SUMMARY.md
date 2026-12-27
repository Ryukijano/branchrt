# BranchRT Gate-0 GB10 Roofline & Kernel Audit Summary

- **Date:** 2026-12-25 (`Europe/London`)
- **Host / Device:** `spark-1240` (`spark-1240-tailscale`), `aarch64`, **`NVIDIA GB10` (`sm_121`, 48 SMs, 24.0 MiB L2)**, **121.69 GiB** unified LPDDR5X (`103.06 GiB` available pre-run, `101.95 GiB` post-run; `>=25 GiB` floor preserved throughout)
- **Toolchain:** driver `580.173.02`, CUDA `13.0.88` (`V13.0.88`, `cuda_13.0.r13.0/compiler.36424714_0`), `torch 2.11.0+cu130` cap `(12, 1)`, `numpy`/`scipy`/`triton` installed (`flash_attn` absent), `/usr/local/cuda-13.0/bin/{nvcc,nsys,ncu,compute-sanitizer}` present, **`perf_event_paranoid=4`** (CUDA events + `nsys` used; `ncu` hardware counters blocked without root/sysctl change)
- **Thermals / Clocks:** idle `32°C / 3.72 W / 208 MHz` → post-warmup `33°C / 4.95 W / 533 MHz` → post-run sustained **`46°C / 19.69 W / 2444 MHz`**
- **Runtime:** **79.69 s** (well under 5 min budget; zero OOMs, zero skipped configs)
- **Artifacts:** [gb10_roofline_probe.py](gb10_roofline_probe.py) | [gb10_roofline_results.json](gb10_roofline_results.json) (mirrored in `~/projects/branchrt/bench/` on `spark-1240-tailscale`)

---

## 1. Measured GB10 Memory Bandwidth (STREAM-like, CUDA Events Median)

| Working Set | Region | `fp16` Copy (GB/s) | `fp16` Scale (GB/s) | `fp16` Triad (GB/s) | `fp16` Clone (GB/s) | `fp32` Copy (GB/s) | `fp32` Triad (GB/s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| **8 MiB** | L2-resident control (≤24 MiB) | **738.4** | 710.4 | 368.4 | 568.6 | 716.7 | 482.6 |
| **64 MiB** | Unified LPDDR5X | 226.0 | 230.9 | 231.6 | 230.4 | **228.7** | 230.8 |
| **256 MiB** | Unified LPDDR5X | 228.5 | 230.6 | **231.9** | 226.8 | 227.5 | 228.9 |
| **512 MiB** | Unified LPDDR5X | 221.6 | 227.7 | 229.1 | 226.6 | 224.9 | 228.5 |
| **1024 MiB** | Unified LPDDR5X | 227.1 | 228.4 | 230.1 | **230.8** | 227.9 | 227.7 |

- **Sustained DRAM ceiling:** **`231.9 GB/s`** triad (`228.7 GB/s` copy, `230.8 GB/s` clone) — **84.9%** of GB10's `273 GB/s` nominal LPDDR5X bandwidth, completely flat from `64 MiB` to `1 GiB`.
- **L2 vs DRAM step:** `8 MiB` copy hits **`738.4 GB/s`** (**3.2×** DRAM BW), confirming clean L2 separation on `24.0 MiB` cache. *(Caveat: `8 MiB` ran right after warmup while SM clocks were ramping from 533 MHz toward 2444 MHz; steady-state L2 BW may be slightly higher.)*

---

## 2. Measured GB10 Dense GEMM Ceilings & Actual Ridge Points

Replaces **both** prior unverified estimates (`~100` / `~97–121` TFLOPS in `docs/v01_kernel_shortlist.md`, and `~150` TFLOPS third-party snippet):

| Precision | Measured Peak (TFLOPS) | Best Shape | Nominal / Prior Est. | Actual Ridge vs Triad `231.9 GB/s` (FLOP/B) | Actual Ridge vs Copy `228.5 GB/s` (FLOP/B) |
|---|---:|---|---|---:|---:|
| **FP32 (IEEE)** | **19.14** | `peak_8192sq` | 31 TFLOPS nominal | **82.6** | 83.8 |
| **TF32** | **43.91** | `rj1b_proxy_B16_fc1` (`40.92` @ 4096²) | *n/p* | **189.4** | 192.2 |
| **BF16** | **98.02** | `peak_8192sq` (`86.40` @ 4096²) | ~97–121 TFLOPS est. | **422.7** | 428.9 |
| **FP16** | **95.57** | `peak_8192sq` (`80.62` @ 4096²) | ~97–121 est. / ~150 web† | **412.2** | 418.2 |

†Confirms `v01_kernel_shortlist.md`'s `~97–121 TFLOPS` estimate (BF16 `98.02`, FP16 `95.57`) and **refutes** the `~150 TFLOPS` third-party figure. Note FP32 IEEE measured **19.14 TFLOPS** (61.7% of 31 TFLOPS nominal) under PyTorch 2.11 `fp32_precision="ieee"`.

### Selected RoboJEPA Shapes on GB10 (Median / IQR, `torch.mm`)

| Shape (`M × K × N`) | AI (FP16/BF16, FLOP/B) | FP32 IEEE (TFLOPS) | TF32 (TFLOPS) | BF16 (TFLOPS) | FP16 (TFLOPS) | FP16 Med / IQR (ms) | Regime vs Ridge `412` |
|---|---:|---:|---:|---:|---:|---:|---|
| `rj22m_B16_fc1` (`9632×512×2048`) | 392.9 | 15.74 | 30.68 | 60.22 | 59.97 | 0.337 / 0.004 | Slightly BW-bound |
| `rj22m_B16_fc2` (`9632×2048×512`) | 392.9 | 13.94 | 39.10 | 76.48 | 71.70 | 0.282 / 0.004 | Near ridge |
| `rj22m_B64_proj` (`38528×512×512`) | 254.3 | 16.28 | 27.50 | 52.62 | 52.47 | 0.385 / 0.006 | **BW-bound** |
| `rj22m_B64_qkv` (`38528×512×1536`) | 380.2 | 16.19 | 32.01 | 54.78 | 55.25 | 1.097 / 0.092 | **BW-bound** |
| `rj22m_B64_out` (`38528×512×1664`) | 387.6 | 16.33 | 30.59 | 56.71 | 57.19 | 1.148 / 0.024 | **BW-bound** |
| `rj22m_B64_fc1` (`38528×512×2048`) | 405.3 | 16.73 | 32.09 | 58.46 | 59.04 | 1.368 / 0.048 | Ridge (tile-limited) |
| `rj22m_B64_fc2` (`38528×2048×512`) | 405.3 | 18.15 | 33.88 | 84.03 | **85.14** | 0.949 / 0.020 | Ridge (89% peak!) |
| `rj22m_B128_fc1` (`77056×512×2048`) | 407.4 | 16.93 | 32.50 | 59.71 | 59.85 | 2.700 / 0.020 | Ridge (tile-limited) |
| `rj22m_B128_fc2` (`77056×2048×512`) | 407.4 | 17.07 | 35.51 | 83.63 | **84.84** | 1.905 / 0.022 | Ridge (89% peak!) |
| `rj1b_proxy_B16_fc1` (`9632×1536×6144`)* | 1089.8 | 18.29 | **43.91** | **89.70** | **88.56** | 2.053 / 0.076 | Compute-bound |

\*Inferred 1B-class width proxy (`d=1536, mlp=6144`).  
**Key `sm_121` finding:** At identical `AI=405–407`, `fc2 (K=2048, N=512)` achieves **84.8–85.1 TFLOPS (89% of peak)** while `fc1 (K=512, N=2048)` stalls at **59.0–59.9 TFLOPS (62% of peak)** — a cuBLAS `mma.sync` tile-efficiency gap, not DRAM bandwidth. Also, because GB10's true FP16 ridge is **`412 FLOP/B`** (nearly identical to L40S `419`), RoboJEPA `FlashAttention` (`AI=401–502`) transitions into **compute-bound** at `KV ≥ 1806` instead of staying BW-bound everywhere as previously estimated under `150 TFLOPS`.

---

## 3. KV-Cache Primitives (FP16, `[B, Hkv=4, T=8, S=602, D=128]`)

| Config | Mode | Total KV (GiB) | `roll_index` Gather (ms / +Trans. GiB) | `torch.cat` Roll (ms / +Trans. GiB) | Single-Slot Slice Copy (ms / +GiB / GB/s) | Single-Slot `index_copy_` (ms / GB/s) | Eager `repeat(T=8)` (ms) | Eager `repeat(ctx=2)` (ms) | **`roll/slot` Speedup** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rj22m_L7_B128_full` | full L=7 | 8.23 | **90.3** / +8.23 | 95.5 / +8.23 | **10.80** / 0.000 / 204.6 | 10.80 / 204.5 | 47.3 | 11.5 | **8.37×** |
| `rj22m_L7_B256_full` | full L=7 | 16.46 | **183.7** / +16.46 | 169.1 / +16.46 | **21.44** / 0.000 / 206.1 | 21.19 / 208.5 | 94.3 | 22.8 | **8.57×** |
| `rj22m_L7_B512_1layer_scaled` | 1L × 7 | 32.92 | **361.5** / +32.92 | 319.6 / +32.92 | **38.54** / 0.000 / **229.3** | 38.46 / **229.8** | 178.2 | 44.5 | **9.38×** |
| `rj1b_L40_B32_full` | full L=40 | 11.76 | **128.6** / +11.76 | 114.9 / +11.76 | **15.88** / 0.000 / 198.8 | 15.95 / 197.9 | 68.7 | 16.9 | **8.10×** |
| `rj1b_L40_B64_full` | full L=40 | **23.52** | **263.8** / **+23.59** | 231.8 / **+23.59** | **31.18** / **0.000** / 202.5 | 31.29 / 201.7 | **135.0** | 32.6 | **8.46×** |
| `rj1b_L40_B128_1layer_scaled` | 1L × 40 | 47.03 | **504.2** / **+47.03** | 451.5 / **+47.03** | **54.85** / **0.000** / **230.2** | 54.74 / **230.6** | 257.2 | 64.4 | **9.19×** |

*(Eff. BW on `roll_index` gather = **215–225 GB/s** = 93–97% of GB10 peak DRAM ceiling; `cat/slot` = **7.24–8.84×**; `roll/idx` = **8.06–9.40×**.)*

- **Key nuance for K1 engineering ROI:** Replacing `roll_index` / `torch.cat` with an in-place ring slot eliminates **`8.23–47.03 GiB` of transient VRAM** and runs **`8.10–9.38×` faster**. **However**, plain PyTorch `single_slot_slice_copy` and `single_slot_index_copy` **already saturate 87% (`L=40` full loop) to 99.5% (`230.6 GB/s`) of GB10's DRAM ceiling!** So an `identity`-only single-slot custom kernel cannot beat PyTorch ring-buffer bandwidth on GB10 by more than `~1.01–1.15×`; custom K1 earns its keep via **(a) shared-prefix zero-copy `ctx=2` indirection** (removing `11.5–64.4 ms` prefix repeats + `25%` KV VRAM, and `47.3–257.2 ms` full `repeat(T=8)`), **(b) optional `quant_i8_sym` / `dequant_i8_sym` codec** (~2× capacity & BW relief on GB10/L40S), or **(c) single-launch multi-layer fusion** for launch-bound small-`B` / H200 regimes.

---

## 4. `compute_new_pose` CPU `scipy` Sync vs Vectorized GPU SO(3)

| `B` | CPU `scipy` Wall Med / IQR (ms) | GPU Vec Wall Med (ms) | GPU CUDA Event Med (ms) | Speedup (Wall) | Max Abs Err vs `scipy` | CPU Cost / 300 Calls (s) | CPU Cost / 2400 Calls (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.394 / 0.009 | 0.312 | 0.311 | **1.3×** | `2.98e-08` | 0.12 | 0.94 |
| 64 | 2.760 / 0.009 | 0.322 | 0.322 | **8.6×** | `2.38e-07` | 0.83 | 6.62 |
| 128 | 5.445 / 0.017 | 0.319 | 0.320 | **17.0×** | `1.19e-07` | 1.63 | 13.07 |
| **512** | **21.645 / 0.051** | **0.323** | **0.320** | **67.1×** | `2.38e-07` | **6.49** | **51.95** |

- Vectorized PyTorch GPU SO(3) matches `scipy.spatial.transform.Rotation.from_euler("xyz", ...)` to **`≤2.38e-7`** (fp32 precision), removes the `@torch.compiler.disable` host sync, and saves **`6.49 s`** per 300-call 22M `B=512` step (**`51.95 s`** per 2400-call 1B step if run at `B=512`; **`6.62 s`** at `B=64`). No custom CUDA kernel needed — **ship as a 20-line PyTorch prerequisite before CUDA Graph / `nsys` post-fix capture**.

---

## 5. Gate-0 GO / NO-GO Verdicts (GB10 v0.1 Kernel Shortlist)

| Candidate | Verdict on GB10 | Evidence & Required Next Gate |
|---|---|---|
| **Pre-kernel Python hygiene** (`T0_KEEP_GPU=1`, cached 3D RoPE `cos`/`sin`, GPU `compute_new_pose()`, plain in-place ring buffer) | **DO FIRST (Mandatory Prerequisite)** | Eliminates `74.6%` DtoH, `6.49 s` CPU pose sync (`67.1×` at `B=512`), and `8.1–9.4×` KV roll overhead + `23.59 GiB` transient (`1B B=64`) using zero custom kernels. |
| **K1 `branch_kv_gather_scatter`** (`cuda-oxide` / `.cu`) | **CONDITIONAL GO — scope to shared-prefix CoW + `int8` codec + multi-layer fusion** | **NO-GO** as an `identity`-only single-slot append on GB10 (PyTorch `index_copy_` already hits **87–99.5%** of `231.9 GB/s`!). **GO** because removing `roll_index`/`torch.cat` saves **8.2–47.0 GiB** transient and `8.1–9.4×`, while zero-copy `ctx=2` indirection + `quant_i8_sym` codec + single-launch `L=40` fusion attack bandwidth/capacity walls PyTorch cannot remove. Confirm post-fix share on live `nsys` trace. |
| **K2 `traj_risk_reduce`** (`cutile-rs` / Triton) | **DEFER (Pending LeWM / Ensemble / Post-Fix `nsys`)** | Still unprofiled on LeWM PushT & RoboJEPA post-fix loop (analytical `<1%` in 22M RoboJEPA). Promote only if post-fix scoring/diff intermediates hit `>=5–10%` step share or `>=2 GiB` peak spike. |
| **K3 `segmented_topk_select`** (`cuda-oxide` / CUB) | **DEFER (Pending CCCL 3.3.0 Baseline)** | `perf_event_paranoid=4` blocks `ncu` here; benchmark vs `cub::DeviceSegmentedTopK` (fixed-size) / `DeviceSegmentedRadixSort` (ragged) on real shapes & replay `t0_speed` tie-drift dumps first. |
| **Dense FP16/BF16 GEMM / FlashAttn custom kernels** | **NO-GO (Reuse cuBLASLt / FA)** | GB10 `fc2` already hits **89% peak (85.1 TFLOPS)**; `fc1` tile gap (62%) belongs to vendor/precision tuning, not custom v0.1 kernels. (Note: `flash_attn` is **not installed** in `~/aimsenv`; check PyTorch SDPA backend during post-fix `nsys`.) |
| **Residual `fused_axial_rope_kv_append`** | **HOLD (#4 Watch)** | Cache RoPE `cos`/`sin` tables in Python first, then re-measure post-fix `nsys` on Spark (and `ncu` on Calder/Aire) before authorizing a kernel. |

### Open Follow-Up
1. Run `nsys` (works despite `perf_event_paranoid=4`!) on the **post-fix** RoboJEPA / LeWM loop on GB10 (remember `flash_attn` is absent in `~/aimsenv`).
2. Replicate this exact roofline probe on **Aire (`L40S`, `sm_89`)** and **Calder (`H200 NVL`, `sm_90`)** where `ncu` counters can validate SOL% & cache-cliff regimes (L40S `96 MiB` L2 vs GB10 `24 MiB` L2).
