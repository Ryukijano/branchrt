# BranchRT v0.1 Standalone Kernel Shortlist & Verification Spec

> **Status:** Read-only design & verification specification (NO repos created, NO packages published, NO GPU jobs launched).  
> **Scope:** Standalone, zero-copy DLPack / `tvm-ffi` GPU kernels targeting **Hugging Face Kernel Hub** (`Ryukijano/<kernel-pkg>` via `hf-kernel-builder`, upstreamable to `kernels-community-rs`), decoupled from the BranchRT runtime.  
> **Primary Evidence Base:** Read-only inspection of `t0_speed` (RoboJEPA 22M on Isambard-AI GH200, jobs `7957418`/`7957898`/`7958269`/`7959104`), `t0_memory` (RoboJEPA 1B on GH200, jobs `7957594`/`7957900`/`7957901`/`7958001`/`7959629`), `pusht_baseline_summary.json` (LeWM PushT, 96.0% success, 113.66 s / 50 eps), and ecosystem web checks (2026-12-25). All projected latencies and arithmetic intensities below are **analytical estimates**, not GPU measurements.

---

## 0. Executive Summary

After separating already-eliminated host bugs (75.2% `features.cpu()` pageable DtoH in RoboJEPA 22M) and excluding operations already shipped in mature libraries (NVIDIA Warp, cuRobo, DeepMind MCTX, FlashAttention-2/3, FlashInfer, cuBLASLt, CCCL/CUB, and `kernels-community-rs`), the **3 highest-ROI standalone v0.1 kernels** are:

| # | Kernel ID (proposed HF package) | Primary Track / Fallback | Core Bottleneck Attacked | Gate-0 Dependency |
|---|---|---|---|---|
| **1** | `branch_kv_gather_scatter` (`branchrt-kv-gather-rs`) | **`cuda-oxide`** (SIMT) / CUDA C++ (`.cu`) | **OOM & BW:** `+1×` KV transient copy (`23.5–47.0 GiB` on 1B RoboJEPA) + `aten::cat`/`copy_`/`gather` (`~9–11 s` in 22M baseline) | **Ready to gate on post-`keep_gpu` `nsys`/`ncu`**, verify KV-cache copy/gather share after Python ring-buffer refactor |
| **2** | `traj_risk_reduce` (`branchrt-traj-risk-rs`) | **`cutile-rs`** (Tile IR) / Triton (`@triton.jit`) | **Intermediate DRAM & launch overhead:** fused streaming latent goal distance (`fp32` accum) + discounted return + Welford/CVaR/MPPI risk reduction | **Gated on Gate-0:** `<1%` in 22M RoboJEPA (`B=1024, H=5`); promote only if large-token scoring, ensemble `M ≥ 4`, or LeWM/MPPI hits `≥10%` |
| **3** | `segmented_topk_select` (`branchrt-seg-topk-rs`) | **`cuda-oxide`** (SIMT) / CUDA C++ + CUB | **Irregular branching selection & tie drift:** variable-length CSR `seg_offsets`, valid-mask filtering, deterministic `(score, -local_idx)` tie-breaking (fixes `98/~6000` tie wobble) | **Gated on Gate-0:** compare directly vs **CCCL 3.3.0 `cub::DeviceSegmentedTopK`** (fixed-size) and `DeviceSegmentedRadixSort` (ragged) first |

**Deferred #4 (Gate-0 watch, NOT v0.1 shortlist):** `fused_axial_rope_kv_append` (3D `(t,y,x)` RoPE + KV write). Do **not** build a kernel until Python caches RoPE `cos`/`sin` tables (eliminating the `einsum`/`pow`/`reciprocal`/`sin`/`cos` host+launch loop observed in `keyavg_ep0_c2.txt`); only profile/kernelize the post-cache residual.

---

## 1. Ecosystem Audit — What Already Ships (Avoid Redundant Rewrites)

Verified against upstream repositories and docs as of **2026-12-25**:

| Ecosystem / Repo | What Already Ships | Gap Relevant to BranchRT (Why v0.1 Doesn't Rewrite It) |
|---|---|---|
| **NVIDIA Warp** (`wp`, `warp.sim`) | `wp.Bvh` (SAH/median/`lbvh`/`cubql`, refit), `wp.HashGrid`, `wp.Volume` (NanoVDB narrow-band SDF), `wp.mesh_query_point`/`_ray`/`_aabb`, `wp.transform_point` ($SE(3)$), `warp.sim` FK/IK/contact, `wp.tile_load`/`tile_store`/`tile_matmul`/`tile_cholesky` (via `cuBLASDx`), reverse-mode autodiff. **Caveat:** geometry queries compute in `fp32`/`int32`; CPU backend is serial; non-semver releases. | No transformer/latent KV branching ring-table gather-scatter; no fused view-weighted latent goal-distance + ensemble risk scorer; no variable-length CSR segmented top-k with deterministic tie-breaking. **Do NOT rewrite BVH, HashGrid, raycast, NanoVDB SDF, or single-pose `SE(3)` transforms.** |
| **cuRobo** ([NVlabs/curobo](https://github.com/NVlabs/curobo)) | Custom CUDA batched FK/IK, sphere-vs-world collision (`WorldVoxelCollision` over TSDF/ESDF with gradients), GPU Bi-RRT/graph seeding, batched B-spline L-BFGS trajectory optimization, MPPI reactive control loop. | Hardcoded to articulated robot kinematics + geometric sphere-ESDF costs. Not a model-independent latent world-model arena/scorer/pruner, and not packaged as standalone DLPack/`tvm-ffi` HF ops. **Do NOT rewrite FK/IK, sphere-ESDF collision, or B-spline L-BFGS.** |
| **DeepMind MCTX** (`google-deepmind/mctx`) | JAX/XLA-native (`jax.jit`, `jax.lax.fori_loop`) batched AlphaZero, MuZero, Gumbel MuZero (PUCT, sequential halving, Q-value transforms, stateless flat-array `Tree`). | **JAX-only**; no standalone PyTorch/CUDA/Rust DLPack/`tvm-ffi` kernels. Its selection/backup patterns inspire K2/K3 without reusing JAX code. |
| **FlashAttention / FlashInfer / cuBLASLt** | Dense FlashAttention-2/3 (`WGMMA`/`TMA`, FP8), FlashInfer paged KV *attention*, `Cascade` shared-prefix decode attention, BSR block-sparse attention, cuBLASLt GEMMs (`nvjet_sm90_*`). | Optimized for attention compute and linear LLM sequences. Does **not** ship a standalone framework-agnostic CoW KV/latent-state **ring-slot gather-scatter + optional row-wise INT8 slot codec** decoupled from the attention kernel. **Do NOT rewrite dense attention or dense GEMM.** |
| **NVIDIA CCCL / CUB** (`cuda.compute`) | `DeviceSegmentedRadixSort`, `DeviceScan`, and (added in **CCCL 3.3.0 / CUDA 13.5**) `cub::DeviceTopK` & **`cub::DeviceSegmentedTopK` (fixed-size segments)**. | `DeviceSegmentedTopK` currently targets **fixed-size segments**, not **variable-length CSR `seg_offsets` + `valid_mask` + deterministic tie-breaking + fused elite weighting**, and is not packaged as a `tvm-ffi` Rust crate on HF Hub. **Must benchmark K3 against CCCL 3.3.0 before claiming any speedup.** |
| **`NVIDIA/cuda-rust` — `cutile-rs`** | Stable Rust **1.89+** tile DSL JIT-compiled via **CUDA Tile IR** to cubin. Tiering: **Tile IR 13.2+** for `sm_80–89`, `sm_100–121`; **13.3+** for `sm_90`, allocations, `gather_scatter_view`, strided views, view atomic reductions, FP4 packing; **13.4+** for `fpowi`, GDC, PDL (`sm_90+`); **13.5+** for multicast, atomic view inbounds, min CTAs/SM (**CUDA 13.5 recommended** for Blackwell). Examples: dense/split-K GEMM, fused QKV, FP32 attention, NVFP4 MoE (`sm_100+`), reductions. | Best fit for **regular, tiled, reduction-heavy kernels (K2)** with safe disjoint output partitions. Less ideal for dynamic CSR/radix-histogram/warp-ballot code (K3). **Duplicate scatter indices in `gather_scatter_view` are documented UB**, and FP4/packed dims cannot be sparse. |
| **`NVIDIA/cuda-rust` — `cuda-oxide`** | Custom `rustc` codegen (pinned nightly + `cargo-oxide` -> Pliron IR -> LLVM IR -> PTX). Explicit SIMT threads/blocks, `DisjointSlice<T>`, `SharedArray`/`DynamicSharedArray`, scoped atomics, warp shuffle/vote/reduce, preview Lean 4 `#[verify]`. | Alpha/experimental: pinned nightly, no arbitrary `std` crates, scoped atomics can bypass L1 or hit profile-specific codegen bugs. Strongest fit for **irregular gather-scatter (K1)** and **warp-ballot/shuffle segmented top-k (K3)** — always keep a CUDA C++ `.cu` fallback. |
| **`huggingface/kernels-community-rs`** ([GitHub](https://github.com/huggingface/kernels-community-rs), [HF](https://huggingface.co/kernels-community-rs)) | Experimental Rust CUDA collection using `cuda-oxide`/`cutile-rs` + Rust host + **`tvm-ffi`/DLPack** + `hf-kernel-builder` (Nix + `build.toml` + `Cargo.lock`). Ships **only LLM micro-kernels**: `activation-rs`, `activation-cutile`, `rmsnorm`, `flash-attn2-rs`. | **Zero** spatial, world-model rollout, branching KV-state arena, trajectory risk-reduction, or segmented top-k kernels exist there. **Do NOT rewrite `rmsnorm`, `gelu`/`silu`, or `flash-attn2`.** |

### Explicitly Rejected / Deferred Non-Shortlist Candidates

| Candidate | Disposition | Reason |
|---|---|---|
| Dense FlashAttention / Tree Attention | **Rejected (reuse)** | `kernels-community/flash-attn3`, FlashInfer `Cascade`/BSR already cover Hopper `WGMMA`/`TMA` and paged prefix sharing. |
| Dense GEMM / `addmm` / RMSNorm / GELU | **Rejected (reuse)** | Already handled by cuBLASLt (`nvjet_sm90_*`), PyTorch `_fused_rms_norm_cutedsl_2`, and `kernels-community-rs/{rmsnorm,activation-cutile}`. |
| Standalone `SE(3)` transform / Depth unproject / BVH / ESDF sphere collision | **Deferred (check Warp/cuRobo)** | Overlaps heavily with Warp (`wp.transform_point`, `wp.Bvh`, `wp.Volume`) and cuRobo (`WorldVoxelCollision`). Only revisit if Gate-0 profiles GeoSurg-WAM and proves Warp/cuRobo leave a >10% fused seam. |
| Standalone `masked_branch_compact` | **Deferred** | Pure stream compaction duplicates `cub::DeviceSelect::Flagged` (`cuda.compute`); only worth writing if Gate-0 shows fused multi-tensor branch compaction beats CUB + K1 gather. |
| `fused_axial_rope_kv_append` (3D `(t,y,x)` RoPE + KV write) | **Deferred (#4 watch)** | `keyavg_ep0_c2.txt` shows heavy `mul`/`neg`/`add` + `einsum`/`pow`/`reciprocal`/`sin`/`cos` (`67,200` calls). **Fix Python-side RoPE `cos`/`sin` table caching first** (algorithm before backend); evaluate a fused kernel only on the post-cache residual. |

---

## 2. Target Hardware & Roofline Baseline Matrix

Attainable performance per architecture follows $P_{\mathrm{attainable}} = \min(P_{\mathrm{peak}},\; B_{\mathrm{mem}} \cdot I)$, where $I$ is arithmetic intensity ($\text{FLOP/B}$). Ridge point $I^* = P_{\mathrm{peak}} / B_{\mathrm{mem}}$.

| Architecture (Host) | SM | Memory & Nominal BW ($B_{\mathrm{mem}}$) | L2 Cache | SMs / SMEM | Dense FP32 (TFLOPS) | Dense TF32 (TFLOPS) | Dense BF16/FP16 (TFLOPS) | Dense FP8 (TFLOPS) | Ridge $I^*_{\mathrm{FP32}}$ / $I^*_{\mathrm{BF16}}$ (FLOP/B) |
|---|---|---|---|---|---|---|---|---|---|
| **H200 NVL** (Calder, x86-64) | `sm_90` | 141 GB HBM3e, **4,800 GB/s** | 50 MB | 132 SMs | 60 *(SXM: 67)* | 418 *(SXM: 494.7)* | 835 *(SXM: 989)* | 1,671 *(SXM: 1,979)* | **12.5** / **174.0** |
| **GB10** (DGX Spark, ARM64) | `sm_121` | 128 GB nominal (~121 GB usable) unified LPDDR5X, **273 GB/s** | 24 MB | 48 SMs, 99 KB SMEM | 31 | *n/p*\* | ~97–121 *(microbench*\*)* | *n/p*\* *(FP4: 500 dense / 1,000 sparse)* | **113.6** / **~366**\* |
| **L40S** (Aire, x86-64) | `sm_89` | 48 GB GDDR6 ECC, **864 GB/s** | **96 MB** | 142 SMs | **91.6** | 183 | 362 | 733 | **106.0** / **419.0** |

*\*GB10 datasheet caveat: NVIDIA publishes FP32 (`31 TFLOPS`) and FP4 (`500 TFLOPS` dense / `1,000 TOPS` sparse) as official headline metrics; standalone dense TF32/BF16/FP16/FP8 peaks are **not officially published** (`n/p`). `~100 TFLOPS` (~97–121) for BF16/FP16 is a third-party microbenchmark estimate used only for directional ridge positioning; replace with measured `ncu` roofline ceilings during Gate-0.*  
*Profile provenance note: RoboJEPA `t0_speed`/`t0_memory` measurements ran on Isambard-AI **GH200** (95 GiB HBM3e, `sm_90`), distinct from Calder's H200 NVL (141 GB).*  
*Key architectural inversions across targets:*
1. **BW gap:** H200 NVL has **17.6×** GB10's and **5.6×** L40S's memory bandwidth.
2. **L2 cache:** **L40S (96 MB)** is **4× GB10 (24 MB)** and **1.9× H200 NVL (50 MB)** — creating a real cache-cliff inversion for `4–80 MiB` working sets.
3. **FP32 non-Tensor compute:** **L40S (91.6 TFLOPS) > H200 NVL (60) > GB10 (31)**, making L40S comparatively forgiving for scalar/transcendental SIMT tails.

---

## 3. Selected v0.1 Standalone Kernels (Top 3)

### Kernel 1: `branch_kv_gather_scatter`
**Fused Prefix-Shared KV/Latent State Arena Gather-Scatter & CoW Ring-Slot Transition**

- **Why #1 highest ROI:** Directly targets the two biggest **post-`keep_gpu`** systems costs measured in RoboJEPA:
  1. `t0_memory` (1B, GH200): KV cache is `0.367 GiB`/candidate (`40 layers × 2(K+V) × 4 kv-heads × T=8 × S=602 × D=128 × fp16` = `394,526,720 B`), and the 8-frame ring-fill triggers a **`+1× KV` transient allocation** (`23.5 GiB` at `B=64`, OOM at `B=128` hitting `92.8 GiB`).
  2. `t0_speed` (22M, GH200 `keyavg_ep0_c2.txt`): after subtracting the `87.26 s` `features.cpu()` bug, `aten::cat` (`4.71 s`, 125.6k calls), KV-slice `aten::copy_` (`>4.5 s`), and `aten::gather` (`~1.4 s`) dominate non-GEMM/non-attention residual time.
  - Analytical traffic reduction at 1B `B=64`: eliminating full ring-roll copies (`50.5 GB` R+W) in favor of single-slot indirect append (`6.3 GB` R+W) cuts theoretical DRAM traffic **8×** and eliminates the `+23.5 GiB` transient peak.

#### 1.1 Exact Math Spec
Two fused entry points operating on a flat multi-layer slot pool (no Python loop over layers $l \in [0, L)$):

1. **`kv_slot_gather_scatter` (branch clone / CoW remap / slot copy across layers):**
   For layer $l \in [0, L)$, output item $i \in [0, N_{\mathrm{ops}})$, head $h \in [0, H_{\mathrm{kv}})$, token $s \in [0, S)$, dim $d \in [0, D)$:
   $$\mathrm{dst}\bigl[l,\, \mathrm{dst\_slot}[i],\, h,\, \mathrm{dst\_t}[i],\, d\bigr] \;=\; \mathcal{C}\!\left(\mathrm{src}\bigl[l,\, \mathrm{src\_slot}[i],\, h,\, \mathrm{src\_t}[i],\, d\bigr]\right)$$
   - If `dst_slot[i] < 0` or `src_slot[i] < 0` (invalid/sentinel mask): skip (no write / no read).
   - **Precondition:** all active `(dst_slot[i], dst_t[i])` pairs are **pairwise disjoint** (enforced at Rust launch boundary and debug-checked via host/device validator mode; duplicate writes are rejected, never silently racing).
   - **Codec $\mathcal{C}$:**
     - `identity`: exact bit-preserving copy (`fp16`/`bf16`/`fp32`).
     - `quant_i8_sym` (row-wise along $D$, group size $G = D$ or $G \in \{32, 64, 128\}$):
       $$a_g = \max_{d \in g} |x_d|,\quad s_g = \begin{cases} a_g / 127 & a_g > 0 \\ 1 & a_g = 0 \end{cases},\quad q_d = \mathrm{clamp}\!\left(\mathrm{rint}(x_d / s_g),\, -127,\, 127\right)$$
       (`rint` = round-to-nearest-even). Stored in `int8` with `fp32` scale $s_g$ (one per group).
     - `dequant_i8_sym`: $\hat{x}_d = \mathrm{cast}_{\mathrm{out}}(q_d \cdot s_g)$ computed in `fp32`.
     - **NaN/Inf handling:** in `identity`, NaN/Inf bits pass through unchanged. In `quant_i8_sym`, non-finite rows clamp to `±127` with scale `inf`/`nan` (or optional strict error flag `err_code[0] |= 1`).

2. **`kv_ring_slot_append` (in-place ring-buffer update for rollout step `t_write`):**
   Given new step tensor `kv_new[L, N_active, H_kv, S_new, D]`, logical ring cursor `ring_pos[N_active]` (mod $T$), and `dst_slots[N_active]`:
   $$\mathrm{arena}[l,\, \mathrm{dst\_slots}[i],\, h,\, \mathrm{ring\_pos}[i] \bmod T,\, s,\, d] \;=\; \mathcal{C}(\mathrm{kv\_new}[l,\, i,\, h,\, s,\, d])$$
   *(Replaces `torch.cat([cache[..., 1:, :], new], dim=t)` and the full-buffer roll copy.)*

#### 1.2 Shapes, Dtypes, Strides & ABI (`tvm-ffi` + DLPack)
- **Dense arena:** `[L, N_slots, H_kv, T, S, D]` (also supports 4D latent state alias `[L, N_slots, S, D]` by passing `H_kv=1, T=1`, and K/V packed `[2, L, ...]`).
- **Index buffers:** `src_slot[N_ops]`, `dst_slot[N_ops]`, `src_t[N_ops]`, `dst_t[N_ops]`, `ring_pos[N_active]` — `int32` or `int64`, contiguous 1D (`stride == 1`).
- **Dtypes:** `fp16`, `bf16`, `fp32` (identity); `fp16`/`bf16` ↔ `int8` + `fp32` scales `[L, N_slots, H_kv, T, S, D/G]` (codec mode).
- **Strides:** Last dimension `D` **must be contiguous (`stride(-1) == 1`)** and 16-byte aligned for `uint4` vectorized loads (`D % 8 == 0` for `fp16`/`bf16`, `D % 4 == 0` for `fp32`, `D % 16 == 0` for `int8`). Leading dimensions accept arbitrary non-negative strides (via explicit `i64` stride struct) so sliced views work zero-copy. Misaligned or non-contiguous `D` falls back cleanly to scalar-width path (still exact, documented slower tier).
- **Aliasing:** `src` and `dst` may alias the same backing buffer **only** for `kv_ring_slot_append` (different `t` slot than read) or strictly disjoint `(src_slot, src_t) ∩ (dst_slot, dst_t) = ∅`. Reject overlapping in-place scatter with explicit `ValueError` via `tvm-ffi`.
- **ABI:** Zero-copy DLPack `TensorView` via `tvm-ffi`, CUDA stream-ordered (`current_stream`), zero implicit allocations, zero CPU syncs. Optional `err_out: int32[1]` device flag when strict validation is requested.

#### 1.3 Track Choice & Fallback
- **Primary:** **`cuda-oxide` (SIMT)** — pinned nightly + `cargo-oxide` (Pliron -> LLVM IR -> PTX). Justified by indirect slot-table indexing across `L` layers in a single launch (zero Python loop), 128-bit `uint4` vectorized coalesced row moves, warp-level `fmaxf` reduction for `quant_i8_sym`, and `DisjointSlice` safety on disjoint destination slots.
- **Fallback:** **CUDA C++ (`.cu`)** with identical C/`tvm-ffi` symbol contract (required if `cuda-oxide` hits PTX lowering issues on `sm_121`, scoped-atomic/L1 quirks, or build-hermeticity snags in `hf-kernel-builder`).
- **Why not `cutile-rs` first:** Tile IR 13.3+ `gather_scatter_view` requires uniform power-of-2 tile shapes, prohibits sparse access along packed dimensions, treats duplicate scatter indices as UB, and cannot as naturally express a fused multi-layer indirect ring-slot table + warp-quant in one launch. Re-evaluate `cutile-rs` for the contiguous fixed-`D` slab copy subset if Tile IR 13.5+ lands cleanly.

#### 1.4 Numerical Tolerances (vs FP64/FP32 Reference)
| Mode / Dtype | Max Abs Error | Max Rel Error | Notes |
|---|---|---|---|
| `identity` (`fp32` / `fp16` / `bf16`) | **`0.0`** (bitwise exact) | **`0.0`** | Verified by `memcmp`/bit-pattern equality including subnormals, `-0.0`, NaN payloads |
| `quant_i8_sym` + `dequant_i8_sym` (`fp16`/`bf16`, $x \sim \mathcal{N}(0,1)$) | $\le \frac{1}{2} s_g + \text{ulp}_{\mathrm{out}}$ (`≤ 2e-2` typical for $|x|\le 2.5$) | `≤ 2e-2` (for $|x| > 0.5$) | Also assert round-trip cosine similarity `≥ 0.9995` and `quant` output `|q_hat - q_ref| ≤ 1` LSB at `.5` tie boundaries |
| `quant_i8_sym` zero row / constant row | `0.0` | `0.0` | Scale forced to `1.0`, output `0` (no div-by-zero NaN) |

#### 1.5 Expected Roofline Regime (Analytical Estimates)
- **Arithmetic intensity:** `identity`: read $2\text{ B}$ + write $2\text{ B}$ = $4\text{ B/elem}$, $0\text{ FLOP} \Rightarrow I = 0.0\text{ FLOP/B}$. `int8 → fp16`: $I \approx 0.33\text{ FLOP/B}$. `fp16 → int8`: $\sim 6\text{ FLOP}/3.031\text{ B} \Rightarrow I \approx 1.98\text{ FLOP/B}$.
- **Regime on ALL three GPUs:** **Strictly memory-bandwidth bound** ($I \ll I^*_{\mathrm{FP32}}$: `12.5` on H200 NVL, `106.0` on L40S, `113.6` on GB10).
- **Illustrative ideal-80%-BW lower bounds (1B RoboJEPA `B=64`, `23.516 GiB` KV pool):**
  - *Full-buffer roll copy (`50.5 GB` R+W):* H200 NVL `~13.2 ms` | L40S `~73.1 ms` | GB10 `~231.2 ms`.
  - *Single-slot ring append (`6.31 GB` R+W):* H200 NVL `~1.64 ms` | L40S `~9.13 ms` | GB10 `~28.9 ms`.
  - **L2 cache note:** Multi-layer 1B KV (`23.5 GiB`) streams straight through L2 on every GPU; small LeWM/22M latent pools (`< 24 MB`) fit L2 on all three (L40S `96 MB` holds up to `~4×` larger hot branch pools than GB10 `24 MB`).
  - **GB10 vs H200 tuning:** Use wider persistent grid / fewer CTAs with high bytes-in-flight (`uint4` + cache-streaming `.cs` / `.cg` hints to avoid L2 thrashing) on H200; verify ARM64 unified-memory page residency & NUMA/coherent L2 behavior on GB10 (do not assume discrete HBM eviction policy matches LPDDR5X!).

#### 1.6 Exact 7-Point Publication Gate
1. **Reference:** Pure-Python NumPy/PyTorch `fp64` reference (`ref_kv_slot_gather_scatter`, `ref_kv_ring_slot_append`) using explicit `float64` quantization math (`np.rint`, `np.clip`).
2. **Randomized + adversarial tests:** Empty (`N_ops=0`), `L=1` and `L=40`, prime `S` (e.g., `601`, `602`, `17`), non-16B-aligned `D` (`1`, `7`, `13`, `127`, `128`, `192`), tail warps (`N_ops=31, 33, 65`), `int32` vs `int64` indices, negative sentinel slots (`-1`), `ring_pos` wraparound (`0, T-1, T, 2T+3`), non-contiguous leading strides (transposed `[H, T]` views), all-zero/constant/subnormal/`±Inf`/`NaN` rows, overlapping-dst error check, and multi-stream launch test.
3. **`compute-sanitizer`** (vanilla `-lineinfo` build for `racecheck`/`initcheck`/`synccheck`; separate run or `--padding 256` for `memcheck`, `--error-exitcode 1 --target-processes all`):
   - `memcheck --padding 256` (catch adjacent-slot OOB and misaligned `uint4` reads),
   - `racecheck` (for `quant_i8_sym` warp/SMEM reductions),
   - `initcheck` (confirm zero reads of unwritten padding/scale bytes),
   - `synccheck` (barrier uniformity across early-exiting sentinel threads).  
   All 4 must report `ERROR SUMMARY: 0 errors`.
4. **Tolerances:** Exact table in §1.4 enforced in CI across `fp32`/`fp16`/`bf16` and `int8` codec.
5. **Gradcheck:** `identity` gather/scatter is linear — verify backward equals inverse scatter-add (atomic/deterministic accumulation when source slots are shared by multiple destination branches — `gradcheck` in `fp64` at small `[L=2, N=6, H=2, T=3, S=4, D=8]`, plus explicit test that `dst` aliasing fails forward/backward cleanly). `quant_i8_sym` is inference/storage-only (explicitly document `non-differentiable`; optional STE deferred).
6. **Benchmarks (≥2 arches, target all 3: GB10, H200 NVL, L40S):** Steady-state latency (CUDA events + synchronized wall timer), effective GB/s, peak VRAM (`max_memory_allocated` & `reserved`) vs: (a) PyTorch eager `torch.cat` + `index_select` / `copy_`, (b) `torch.compile(max-autotune-no-cudagraphs)`, (c) FlashInfer `append_paged_kv_cache` (where linear layout matches), (d) Python single-slot ring buffer without fusion. Shapes: RoboJEPA 22M (`B∈{64,128,512}`), 1B (`B∈{16,32,64}`), LeWM (`D=192..768, B=1024..8192`).
7. **Reproducible artifact:** Pinned `rust-toolchain.toml`, `Cargo.lock`, `build.toml` (CUDA Toolkit + Tile IR/PTX target flags + `tvm-ffi` version), git SHA, exact `bench.py` command, and raw JSON output committed alongside the crate.

---

### Kernel 2: `traj_risk_reduce`
**Fused Streaming Latent Goal-Distance, Discounted Return & Ensemble-Risk Reduction**

- **Why #2 highest ROI:** Directly implements BranchRT's core planning objective $J_i = \sum_{t=0}^{H-1}\gamma^t r(z_t^{(i)}, a_t^{(i)}) - \lambda U_i$ **in a single streaming `cutile-rs` kernel**, matching `t0_memory`'s strict **`fp32` accumulation invariant** (*"scorer l1 accumulates fp32"*).
  - Eliminates intermediate `[B, H, V, P_h, P_w]` error tensors when scoring full latent grids (at 1B RoboJEPA `B=1024, H=5, V=2, P=300, D=1664`, `z` alone is **`9.521 GiB` in `fp16` / `19.04 GiB` in `fp32`**; unfused `abs(z - g).mean()` reads+writes `~8–10×` more DRAM bytes than a fused single-pass read!).
  - For lightweight dynamics planners (LeWM PushT, MPPI, ensemble CEM at `M=4..16, B=4096, H=32`), collapses `~10–15` small PyTorch reduction/variance/softmax launches over an L2-resident `4 MiB` tensor into **1 kernel**.
  - **Showcase for `cutile-rs`:** regular tiled reduction + pointwise math + strict disjoint output partitions + clean upstream PR fit for `kernels-community-rs`.

#### 2.1 Exact Math Spec
Two fused modes inside one crate:

1. **Mode A — `latent_goal_score` (view-weighted online latent distance, zero materialized diff tensor):**
   Given predicted latents $z[B, H, V, P, D]$, goal $g[V, P, D]$ (or per-batch $g[B, V, P, D]$), view weights $w[V]$, optional discount $\gamma \in (0, 1]$, and metric $\in \{\text{L1}, \text{L2}^2, \text{Cosine}\}$:
   - Per `(b, t, v)` step similarity (accumulated strictly in **`fp32`**, or pairwise/`f64` in ref):
     - **L1:** $d_{b,t,v} = -\frac{1}{P D} \sum_{p=0}^{P-1}\sum_{d=0}^{D-1} |z_{b,t,v,p,d} - g_{v,p,d}|$ (matches RoboJEPA sign convention: higher = better)
     - **L2²:** $d_{b,t,v} = -\frac{1}{P D} \sum_{p,d} (z_{b,t,v,p,d} - g_{v,p,d})^2$
     - **Cosine:** $d_{b,t,v} = \frac{1}{P}\sum_p \frac{\langle z_{b,t,v,p,:}, g_{v,p,:}\rangle}{\max(\|z\|_2 \|g\|_2,\; \varepsilon)}$ ($\varepsilon = 10^{-8}$)
   - View-weighted & discounted return:
     $$G_b = \sum_{t=0}^{H-1} m_{b,t}\, \gamma^t \sum_{v=0}^{V-1} w_v\, d_{b,t,v}$$
     where optional mask $m_{b,t} \in \{0, 1\}$ (from `valid_len[b]` or `done[b,t]`, stops summing strictly *after* first `done=True` step — inclusive vs exclusive flag explicit!).

2. **Mode B — `ensemble_risk_reduce` (scalar discounted return + uncertainty/risk across ensemble $M$):**
   Given step rewards $r[M, B, H]$ (or ragged CSR `r_flat[M, total_steps]`, `seg_offsets[B+1]`):
   - Per-member discounted return (in `fp32`, Horner or explicit $\gamma^t$ recurrence):
     $$G_{m,b} = \sum_{t=0}^{L_b - 1} \gamma^t\, r_{m,b,t} \quad\text{(if } L_b = 0:\; G_{m,b} = -\infty \text{ sentinel)}$$
   - Across ensemble members $m \in [0, M)$, single-pass **Welford** online mean/variance (avoiding catastrophic cancellation of $\mathbb{E}[X^2]-\mathbb{E}[X]^2$!):
     $$\mu_b = \frac{1}{M}\sum_{m=0}^{M-1} G_{m,b},\qquad \sigma_b = \sqrt{\frac{1}{M - \text{ddof}}\sum_{m=0}^{M-1}(G_{m,b} - \mu_b)^2 + \varepsilon_{\mathrm{var}}}$$
     (`ddof ∈ {0, 1}`, default `0` for `M=1` safety; $\varepsilon_{\mathrm{var}} = 10^{-12}$ for finite autograd grads at $\sigma=0$).
   - Risk-adjusted score (selectable `risk_mode`):
     - `mean_std`: $J_b = \mu_b - \lambda \sigma_b$ (default BranchRT objective),
     - `free_energy` (MPPI): $J_b = -\frac{1}{\beta}\left(c_b + \log \frac{1}{M}\sum_m \exp(-\beta (G_{m,b} - c_b))\right)$ with max-shift $c_b$ (inverse for maximize vs minimize explicit via `maximize: bool`),
     - `cvar_alpha`: mean of worst $\max(1, \lceil \alpha M \rceil)$ members (for small $M \le 32$ held in tile registers).
   - **NaN/Inf handling:** any non-finite input in a valid (`m_{b,t}=1`) step propagates `NaN` to that branch's `score[b]` (never silently ignored); masked-out steps (`m_{b,t}=0`) **must** ignore `NaN`/`Inf` (multiply-by-zero forbidden — use explicit predicated select!).

#### 2.2 Shapes, Dtypes, Strides & ABI (`tvm-ffi` + DLPack)
- **Mode A:** `z: [B, H, V, P, D]` (`fp16`/`bf16`/`fp32`), `g: [V, P, D]` or `[B, V, P, D]`, `w: [V]` (`fp32`), optional `valid_len: [B]` (`int32`) or `done: [B, H]` (`bool`/`uint8`). Output: `score: [B]` (`fp32`), optional `step_dist: [B, H, V]` (`fp32`).
- **Mode B (dense):** `r: [M, B, H]` (`fp16`/`bf16`/`fp32`), optional `valid_len[B]`. Outputs: `score[B]`, `mean[B]`, `std[B]` (all `fp32`).
- **Mode B (ragged):** `r_flat: [M, total_steps]`, `seg_offsets: [B+1]` (`int32`/`int64`, monotone, `seg_offsets[0]=0`, `seg_offsets[B]=total_steps`).
- **Strides:** Last dim (`D` in Mode A, `H` in Mode B) contiguous for vectorized tile loads; arbitrary outer strides accepted via `i64` stride metadata. Output tensors contiguous `fp32` (`stride == 1`).
- **Aliasing:** Inputs strictly read-only, disjoint from outputs.
- **ABI:** Zero-copy DLPack `TensorView` via `tvm-ffi`; supports PyTorch `torch.autograd.Function` wrapper calling separate `traj_risk_reduce_bwd` kernel.

#### 2.3 Track Choice & Fallback
- **Primary:** **`cutile-rs` (Tile Track)** — stable Rust `1.89+`, JIT via CUDA Tile IR (`13.2+` for `sm_89`/`sm_121`, `13.3+` for `sm_90`; `CUDA 13.5` recommended). Ideal match: pure tiled reduction over `(P, D)` and `(M, H)`, zero atomics (one CTA/tile group owns disjoint output `b` or `(b, t)` via split-tile partial reduction if `B` is small), `fp32` tile accumulator, clean borrow-checked disjoint output partitions.
- **Fallback:** **Triton (`@triton.jit`)** with identical `fp32`-accumulated math and test suite (covers any Tile IR version gap or autotune regression on `sm_89`/`sm_121`, and provides the `tilegym`-style autotune baseline).

#### 2.4 Numerical Tolerances (vs FP64 Reference)
| Input Dtype | Accum / Output Dtype | Mode A (L1 / L2² / Cosine) Max Abs / Rel | Mode B (Discounted + Welford / LSE) Max Abs / Rel |
|---|---|---|---|
| `fp32` | `fp32` / `fp32` | `1e-5` / `1e-5` | `1e-5` / `1e-5` (at $H \le 128$, well-conditioned) |
| `fp16` | `fp32` / `fp32` | `1e-4` / `1e-3` *(vs fp64 of fp16-cast inputs: `1e-5`/`1e-5`)* | `1e-4` / `1e-3` *(vs fp64 of fp16-cast inputs: `1e-5`/`1e-5`)* |
| `bf16` | `fp32` / `fp32` | `5e-4` / `5e-3` *(vs fp64 of bf16-cast inputs: `1e-5`/`1e-5`)* | `5e-4` / `5e-3` *(vs fp64 of bf16-cast inputs: `1e-5`/`1e-5`)* |

- **Chunking invariance check (BranchRT contract):** verify `score[b]` matches across batch chunkings (`B=64` vs `B=512` vs `B=1024`) within **`≤ 1e-6` abs** (`t0_memory` measured `≤ 1.2e-7`!).
- **Masked-NaN test:** `r[m, b, t] = NaN/Inf` at `t >= valid_len[b]` must produce bit-clean finite `score[b]` matching truncated tensor.
- **Welford cancellation test:** `r` centered at `1e6 ± 1e-2` — assert variance matches `fp64` within `1e-3` rel (where naive `E[X²] - E[X]²` catastrophically collapses!).

#### 2.5 Expected Roofline Regime (Analytical Estimates)
- **Arithmetic intensity:**
  - Mode A L1 (`fp16` `z`, L2-resident `g = 1.904 MiB`): `sub + abs + add` = `3 FLOP / 2 B` = **`1.5 FLOP/B`** (Cosine: **`~3.0 FLOP/B`**).
  - Mode B (`fp32` `r`): `~6–8 FLOP / 4 B` = **`1.5–2.0 FLOP/B`**.
- **Regime on ALL three GPUs:** **Memory-bandwidth bound** at large tensors ($I \approx 1.5\text{–}3.0 \ll I^*_{\mathrm{FP32}}$ on all three: `12.5` H200, `106.0` L40S, `113.6` GB10), and **launch-latency bound** at small planning tensors (`4 MiB`).
- **Illustrative ideal-80%-BW lower bounds:**
  - Mode A (`[1024, 5, 2, 300, 1664]` `fp16`, `10.224 GB` read once, `g = 1.904 MiB` fits L2 on all 3 GPUs): H200 NVL `~2.66 ms` | L40S `~14.8 ms` | GB10 `~46.8 ms` (vs `~20–50+ ms` on H200 / `~350+ ms` on GB10 if unfused intermediate diff tensors miss L2!).
  - Mode B (`M=8, B=4096, H=32` `fp32`, `4.0 MiB`): **fits L2 on all 3 GPUs**; single-kernel fusion dominates by eliminating ~10–15 Python/ATen kernel launches (~50–150 µs launch floor vs ~5–15 µs fused!).

#### 2.6 Exact 7-Point Publication Gate
1. **Reference:** `torch.float64` reference implementing exact L1/L2²/Cosine, masked discount, Welford variance, LSE free-energy, and `cvar_alpha`.
2. **Randomized + adversarial tests:** `B ∈ {1, 7, 64, 512, 1024, 4096}`, `H ∈ {1, 5, 16, 32, 128}`, `M ∈ {1, 2, 4, 8, 16}`, prime `P, D` (`300`, `301`, `1664`, `1667`), `valid_len=0` (empty branch), `valid_len=H`, `NaN`/`Inf` behind mask vs inside valid region, `1e6 ± 1e-2` Welford stress, `gamma ∈ {0.0, 0.99, 1.0}`, `ddof=1` with `M=1` rejection, chunk invariance (`64` vs `512` vs `1024`), non-contiguous outer strides.
3. **`compute-sanitizer`** (vanilla `-lineinfo`, `--error-exitcode 1`): `memcheck --padding 256`, `racecheck`, `initcheck`, `synccheck` — all `0 errors`.
4. **Tolerances:** §2.4 table (both vs `fp64(true)` and `fp64(cast(x))`), plus `≤ 1e-6` batch-chunk invariance.
5. **Gradcheck:** `torch.autograd.gradcheck` in `fp64` (`eps=1e-6, atol=1e-4, rtol=1e-3`) for Mode A (L1 away from 0, L2², Cosine) and Mode B (`mean_std` with $\varepsilon_{\mathrm{var}}=10^{-12}$ including constant/zero-variance rows, `free_energy` LSE, `cvar_alpha` subgradient away from ties) with `valid_len` masks verifying zero grad on masked entries!
6. **Benchmarks (≥2 arches, target all 3):** Latency, effective GB/s, peak VRAM vs: (a) PyTorch eager, (b) `torch.compile`, (c) Triton fused `@triton.jit` baseline. Workloads: RoboJEPA Mode A (`B=64/512/1024, H=5, V=2, P=300, D=1664`) and LeWM/MPPI Mode B (`M∈{1,4,8}, B∈{1024,4096,16384}, H∈{8,32,64}`).
7. **Reproducible artifact:** `rust-toolchain.toml` (stable `1.89+`), `Cargo.lock`, `build.toml` (pinning Tile IR version per SM: `13.2`/`13.3`/`13.5`), `CUTILE_TILEIRAS_PATH` version recorded, git SHA, benchmark JSONs.

---

### Kernel 3: `segmented_topk_select`
**Variable-Length Masked Segmented Top-K with Deterministic Lexicographic Tie-Breaking**

- **Why #3 highest ROI:** Branching planners (variable fan-out beam search, Gumbel sequential halving / MCTS, continuous-batched CEM across concurrent planning requests) must select top-$K$ elites from **ragged, masked** segments without padding to `[G, max_len]` or looping in Python.
  - **Solves a real observed BranchRT drift bug:** `t0_speed/README.md` measured **`98 / ~6000` elite-set index mismatches** and **`2 / 20` top-1 flips** (max **`0.031 L2`** executed action drift) between `128×8` and `chunk 512` layouts due to tied-score ordering wobble! Packing `(sortable_key, tie_break_idx)` into a deterministic total order guarantees identical elites across chunkings, batch layouts, and GPUs.
  - **Non-redundancy boundary vs CCCL 3.3.0:** `cub::DeviceSegmentedTopK` (CUDA 13.5 / CCCL 3.3.0) handles **fixed-size segments only**; `cub::DeviceSegmentedRadixSort` performs a **full sort** of all $N_g$ elements ($O(N_g)$ passes) rather than selecting $K \ll N_g$ (e.g., $K=20$ of $N_g=1024$). Our kernel targets **variable-length CSR segments + `valid_mask` + deterministic tie-breaking + optional fused elite softmax weights**.

#### 3.1 Exact Math Spec
Given flat scores `scores[N_total]`, monotone CSR `seg_offsets[S+1]` (`seg_offsets[0]=0`, `seg_offsets[S]=N_total`), optional `valid_mask[N_total]` (`bool`/`uint8`), `k: int32`, `largest: bool`:
- Define total-order comparison for segment $s$ with slice $[a_s, b_s)$, $n_s = b_s - a_s$, local index $\ell = j - a_s$:
  - Invalid items (`valid_mask[j] == 0`) are excluded (treated as having lower rank than every valid item).
  - Map finite/Inf IEEE-754 float `x` to order-preserving unsigned integer `key(x)` (canonicalizing **`-0.0 → +0.0`** so signed zeros tie identically!):
    - `u = float_to_bits(x == 0.0 ? +0.0 : x)`
    - `skey = (u & 0x8000_0000) ? ~u : (u ^ 0x8000_0000)` (for `fp32`; analogous 16-bit transform for `fp16`/`bf16`).
    - If `largest=True`, select maximum `(skey, ~local_idx)` (smallest local index wins exact ties!); if `largest=False`, select minimum `(skey, local_idx)` (smallest local index wins ties!).
  - **NaN policy (explicit `nan_mode`):**
    - `suppress` (default for planning): NaN behaves worse than `-Inf` (`largest=True`) / `+Inf` (`largest=False`) and is masked out of elite weights unless fewer than `k` non-NaN valid entries exist.
    - `propagate`: if any valid entry in segment $s$ is NaN, emit `NaN` at rank 0 (matches strict verification mode).
- Output per segment $s$ (padded to length $K$):
  - `topk_vals[S, K]` (exact original dtype, `−Inf`/`+Inf` padding if valid count $v_s < K$),
  - `topk_idx[S, K]` (`int32` or `int64`, global or local via `return_global_idx: bool`; `-1` sentinel if $v_s < K$),
  - optional `valid_counts[S]` (`int32`),
  - optional `elite_weights[S, K]` (`fp32`, stable softmax over valid top-`min(k, v_s)` entries at temperature `tau > 0`, `0.0` on padded slots — fuses the CEM/MPPI refit weight step!).
- **Algorithmic tiers (dispatched by segment size $n_s$ and $K$):**
  1. **Warp/CTA register bitonic / insertion heap** for small $n_s \le 2048$ and $K \le 64$ (1 pass, zero DRAM workspace, pure `__shfl_xor_sync` / `__ballot_sync`!).
  2. **CTA shared-memory 8-bit/4-bit radix-select** (4× or 8× histogram passes over `skey` -> isolate $K$-th pivot -> warp-ballot compact `>` pivot + deterministic smallest-index fill for `==` pivot) for $n_s > 2048$ or $K > 64$ — avoids full radix sort!

#### 3.2 Shapes, Dtypes, Strides & ABI (`tvm-ffi` + DLPack)
- **Inputs:** `scores: [N_total]` (`fp32`, `fp16`, `bf16`; contiguous `stride == 1`), `seg_offsets: [S+1]` (`int32`/`int64`, contiguous), optional `valid_mask: [N_total]` (`uint8`/`bool`, contiguous).
- **Scalars:** `k ∈ [1, 1024]` (v0.1 fast path `k ≤ 128`, general radix-select up to `1024`), `largest: bool`, `nan_mode`, `return_global_idx: bool`, optional `tau: fp32` (`None` skips softmax).
- **Outputs:** `topk_vals[S, k]`, `topk_idx[S, k]`, optional `valid_counts[S]`, optional `elite_weights[S, k]` — all contiguous, pre-allocated by caller (or allocator callback) for **zero internal workspace** in Tier 1 and explicit caller-supplied scratch buffer in Tier 2 (CUDA-graph-capture compatible!).
- **Aliasing:** All inputs disjoint from outputs.
- **ABI:** Zero-copy DLPack `TensorView` via `tvm-ffi`, CUDA stream-ordered, **zero host-device sync** (no `.item()` or `cudaMemcpyDtoH` to inspect $n_s$!).

#### 3.3 Track Choice & Fallback
- **Primary:** **`cuda-oxide` (SIMT)** — pinned nightly + `cargo-oxide`. Justified by warp ballot/popcount compaction (`__ballot_sync`, `__popc`), warp shuffles (`__shfl_xor_sync`), shared-memory histogramming (`SharedArray`), bitwise IEEE-754 sortable key transforms, and dynamic ragged CSR dispatch.
- **Fallback:** **CUDA C++ (`.cu`)** wrapping **CCCL/CUB** (`cub::BlockRadixSort` / `DeviceSegmentedRadixSort` / `DeviceSegmentedTopK` when uniform) with identical deterministic tie-break key packing and `tvm-ffi` ABI.
- **Why not `cutile-rs`:** Ragged CSR segments, variable histogram counts, and warp-level ballot prefix compaction are fundamentally SIMT control-flow patterns poorly matched to uniform tile views.

#### 3.4 Numerical Tolerances (Exact Order & Bitwise Equality!)
- **`topk_vals` / `topk_idx`:** **ZERO tolerance (`0` mismatches, bitwise exact!)** against `fp64` reference sort with exact `(skey, ±local_idx)` tie-breaking, for every dtype (`fp32`, `fp16`, `bf16`), including exact ties, `-0.0` vs `+0.0`, subnormals, `±Inf`, and `NaN` policies.
- **`elite_weights` (optional fused softmax, `fp32`):** max abs **`≤ 1e-6`**, max rel **`≤ 1e-5`**, `|sum(w) - 1.0| ≤ 1e-6` (when $v_s \ge 1$), exact `0.0` on padded/invalid slots.

#### 3.5 Expected Roofline Regime (Analytical Estimates)
- **Arithmetic intensity:** Single-pass top-k / radix-select does `~4–12` bit/ALU ops per `4 B` `fp32` score read $\Rightarrow I \approx 1.0\text{–}3.0\text{ FLOP/B}$.
- **Regime by working set (real L2 cache-cliff across our 3 GPUs!):**
  - `S=1..64, N=1024` (`4 KiB – 256 KiB`): **warp-sync / launch-latency bound** on all 3 GPUs.
  - `S=1024, N=1024` (`4.0 MiB`): **L2-resident on ALL 3 GPUs** (GB10 `24 MB`, H200 `50 MB`, L40S `96 MB`). Effective BW governed by L2 bandwidth and SM count (`L40S 142` ≈ `H200 132` >> `GB10 48`).
  - `S=4096, N=4096` (`64.0 MiB`): **DRAM-BW bound on GB10 (`24 MB` L2) and H200 NVL (`50 MB` L2), L2-resident on L40S (`96 MB` L2)!** — textbook cross-architecture cache-cliff validation case!
- **Note on GB10 vs H200:** At small `S` (e.g., single-request RoboJEPA CEM `S=1, N=1024`), launch overhead (`~5–10 µs`) dominates on every GPU; keep the kernel CUDA-graph capturable (zero workspace allocs, fixed grid) so it fuses cleanly into planner loops!

#### 3.6 Exact 7-Point Publication Gate
1. **Reference:** Python `numpy`/`torch` stable lexicographic `fp64` reference (`ref_segmented_topk`) explicitly handling `-0.0`, `±Inf`, `NaN` policies, `valid_mask`, and `-1` padding.
2. **Randomized + adversarial tests:** Empty tensor (`S=0`), empty segment (`n_s=0`), `n_s < k`, `n_s == k`, `n_s > k` (including `n_s = 1, 31, 32, 33, 1023, 1024, 1025, 100000`), wildly skewed ragged segments (one `n_s=100000` + 1023 segments of `n_s=1`), **all-equal ties** (assert indices `[0,1,...,k-1]`!), `-0.0` vs `+0.0` mixes, subnormals, `±Inf`, all-`NaN` segment, `all-masked` segment, `k=1, 20, 32, 64, 128, 256`, `largest=True/False`, `int32`/`int64` offsets, Tier 1 ↔ Tier 2 boundary cross-check (`n_s=2048` vs `2049`), and **explicit RoboJEPA tie-replay regression test** using saved `t0_speed` dump scores.
3. **`compute-sanitizer`** (vanilla `-lineinfo`, `--error-exitcode 1`): `memcheck --padding 256`, `racecheck` (CRITICAL — heavy SMEM histograms + ballot compaction!), `initcheck` (verify unwritten tail/padding slots never read!), `synccheck` (CRITICAL — divergent ragged CTAs / early exits must never diverge `__syncthreads`/`__syncwarp`!). All `0 errors`.
4. **Tolerances:** Bitwise exact `topk_vals` & `topk_idx` (`0` mismatches); `elite_weights` `≤ 1e-6` abs.
5. **Gradcheck:** `topk_idx` non-differentiable; **scatter-gather value gradcheck** (`∂L/∂scores[topk_idx] = ∂L/∂topk_vals`, `0` elsewhere, tested with **unique** keys via `fp64` autograd + explicit test confirming `0` grad on masked/padded slots); if `elite_weights` enabled, verify exact softmax Jacobian wrt `topk_vals` in `fp64`.
6. **Benchmarks (≥2 arches, target all 3):** Latency, effective GB/s, peak VRAM vs: (a) PyTorch padded `torch.topk`, (b) PyTorch Python loop over ragged segments, (c) `torch.compile`, (d) **CCCL 3.3.0 `cub::DeviceSegmentedTopK`** (on fixed-size uniform regime!), (e) **CCCL `cub::DeviceSegmentedRadixSort`** (on ragged regime!). Shapes: `(S, N, K) ∈ {(1,1024,20), (64,1024,20), (1024,1024,20), (4096,4096,16), (skewed ragged)}`.
7. **Reproducible artifact:** `rust-toolchain.toml`, `Cargo.lock`, `build.toml` (pinning CUDA 13.5 / CCCL 3.3.0 version for baseline parity), git SHA, benchmark JSONs including fixed-size vs ragged breakdown.

---

## 4. Packaging, Build & HF Kernel Hub Standards (Shared Across v0.1 Crates)

Following `huggingface/kernels-community-rs` and `cuda-rust-hf-kernels`:
- **Independent crates first:** Each kernel ships as its own standalone repo/package under `Ryukijano/<kernel-pkg>` (loadable via `kernels.get_kernel(...)`, zero BranchRT runtime dependency) before proposing upstream PRs to `kernels-community-rs`.
- **Layout:** `build.toml` (`[general]` `version=1`, `edition=6`, `backends=["cuda"]`, `[cargo] cargo-manifest="Cargo.toml"`), pinned `Cargo.lock`, `rust-toolchain.toml`, `cdylib` crate linking `tvm-ffi` + DLPack (`apache-tvm-ffi` / `tvm-ffi-config`), git-tracked sources for Nix hermetic builds (`hf-kernel-builder check-config` → `build-and-copy -L` → `build-and-upload`).
- **Dual-track CI hygiene:** Keep `cuda-oxide` (pinned nightly) and `cutile-rs` (stable `1.89+`, Tile IR `13.2`/`13.3`/`13.5`) in separate Cargo workspaces/packages so nightly compiler bumps never break stable Tile builds. Every kernel exposes a Python-visible backend query (`ops.backend_info()`) reporting `{track, cuda_version, tile_ir_version, arch, fallback_used}`.
- **No silent fallbacks or copies:** Non-contiguous/unsupported dtype/alias violations raise explicit exceptions unless caller passes `allow_fallback=True`.

---

## 5. Gate-0 Profiling Dependencies & GO / DEFER / KILL Criteria

**Nothing in §3 enters implementation or repo publishing until `BranchRT Profiler & Gatekeeper` completes Gate-0 profiling** across **GB10 (`sm_121`)**, **H200 NVL (`sm_90`)**, and **L40S (`sm_89`)** on clean, post-fix Python baselines:

### Mandatory Pre-Kernel Python Fixes (Do NOT Measure Against Dirty Baselines)
1. **`T0_KEEP_GPU=1` + chunking (`T0_CHUNK`) + `expandable_segments:True`** (already shown in `t0_speed`/`t0_memory` to eliminate the `75.2%` `features.cpu()` DtoH bug and `~11 GiB` allocator fragmentation).
2. **Cache 3D RoPE `cos`/`sin` tables in Python** (eliminating `aten::einsum`/`pow`/`reciprocal`/`sin`/`cos`/`repeat` recomputation seen in `keyavg_ep0_c2.txt` before profiling residual `mul`/`neg`/`add`).
3. **Minor data-hygiene reconciliation:** `t0_speed/README.md` notes `features = [128,1,2,15,20,1664] fp32 ≈ 255 MB`, whereas exact arithmetic yields **`487.5 MiB` (`511.2 MB`)** in `fp32` and **`243.75 MiB` (`255.6 MB`)** in `fp16`. Confirm actual dtype of the `1590` copied tensors during Gate-0 `nsys` capture.

### Per-Kernel Gate-0 Matrix

| Kernel | Required Gate-0 Measurement (`nsys` / `ncu`) | **GO** Criterion | **DEFER / KILL** Criterion |
|---|---|---|---|
| **K1 `branch_kv_gather_scatter`** | Post-`keep_gpu` RoboJEPA 22M (`B=512`) & 1B (`B=64`) KV roll/copy/gather % of CUDA time, peak transient VRAM (`rollout_h3`), `ncu` DRAM throughput (`dram__throughput.avg.pct_of_peak_sustained_elapsed`), plus LeWM & GeoSurg latent-clone traces. | Copy/cat/gather **`≥ 10%`** of post-fix step time on ≥1 target GPU **OR** `+1× KV` transient eliminates OOM/doubles feasible batch `B` (`64 → 128` on 1B / enables larger `B` on 48 GB L40S), **AND** `≥ 1.5×` microbench speedup vs Python ring-buffer baseline. | Pure Python pre-allocated ring buffer already cuts transient to `<5%` AND residual copy/gather is **`< 5%`** across all 3 GPUs → **DEFER** to v0.2 runtime arena. |
| **K2 `traj_risk_reduce`** | Post-`keep_gpu` scoring share in RoboJEPA 22M/1B **and** LeWM PushT (`pusht_baseline_summary.json` shows `113.66 s / 50 eps` with no op-level trace yet!) + synthetic large-grid/ensemble (`M=8, B=4096, H=32`) launch counts and L2 hit rates (`lts__t_sector_hit_rate`). | Scoring/reduction + materialized diff intermediates **`≥ 10%`** of control step (or `≥ 2 GiB` peak VRAM spike) in ≥1 real workload (LeWM / GeoSurg / ensemble CEM), **AND** `≥ 1.5×` end-to-end stage win vs `torch.compile` and Triton baseline. | Only `< 2%` across all target workloads (Gate F) → **DEFER** (keep as `cutile-rs` packaging pilot only if explicitly requested for upstreaming). |
| **K3 `segmented_topk_select`** | Measure **CCCL 3.3.0 `cub::DeviceSegmentedTopK`** (fixed-size) + **`DeviceSegmentedRadixSort`** (ragged) + padded `torch.topk` on real RoboJEPA/LeWM/beam shapes (`S=1..4096, N=1024..4096, K=16..64`) + replay tie-drift audit across architectures. | Ragged/masked workloads show **`≥ 1.5×`** vs `DeviceSegmentedRadixSort` & padded `torch.topk` **OR** deterministic tie-breaking is mandated to pass BranchRT's `0/20` top-1 flip gate where PyTorch/CUB nondeterminism fails. | Fixed-size CCCL 3.3.0 `DeviceSegmentedTopK` matches BranchRT needs AND meets deterministic tie-break contract within `1.2×` → **KILL custom K3**, wrap CCCL via `cuda.compute`/thin FFI instead! |
| **#4 Watch: `fused_axial_rope_kv_append`** | Re-measure `mul`/`neg`/`add` + KV append **after** Python RoPE `cos`/`sin` table caching on RoboJEPA 22M/1B. | Post-cache axial RoPE + append remains **`≥ 10%`** of post-`keep_gpu` step time on ≥1 GPU. | Drops `< 5%` after table caching + FlashInfer append → **DROP**. |

---

## 6. Key Risks & Mitigations

- **`cuda-oxide` alpha compiler risk:** Pinned nightly breakage, scoped-atomic L1 bypass, or missing `sm_121` lowering → **Mitigation:** mandatory `.cu` fallback implementing the identical `tvm-ffi` ABI; keep `cutile-rs` (stable `1.89+`) in a separate crate.
- **Tile IR / CUDA Toolkit drift:** `sm_90` requires Tile IR `13.3+` (vs `13.2+` for `sm_89`/`sm_121`), and CCCL 3.3.0 requires CUDA `13.5` → **Mitigation:** pin toolkit versions explicitly in `build.toml`, verify installed versions *before* authoring kernels (do not assume Calder/Aire/Spark match!), and query `ops.backend_info()`.
- **GB10 unified-memory mismatch:** HBM3e-tuned tile/cache hints can regress on 273 GB/s coherent LPDDR5X (`sm_121`) → **Mitigation:** always benchmark and autotune per architecture; never transfer H200 optimum blindly to GB10.
- **Premature micro-optimization:** All three kernels remain **proposals pending Gate-0** (`BranchRT Profiler & Gatekeeper`); none bypass the `≥1.5×` end-to-end threshold or the 7-point gate.

---

## 7. Primary References

- Local evidence (read-only): `D:\Projects\world_models_interpra\isambard\rankability\results\t0_speed\README.md`, `...\t0_speed\profile\profile_128x8_7957418\keyavg_ep0_c2.txt`, `...\t0_memory\README.md`, `...\t0_memory\profile_1b_s{128_base,128_expand,64_expand}.json`, `...\t0_memory\killtest_1b_64x16.json`, `D:\Projects\world_models_interpra\isambard\lewm\runs\pusht_baseline\pusht_baseline_summary.json`.
- Upstream docs/repos verified 2026-12-25: [`huggingface/kernels-community-rs`](https://github.com/huggingface/kernels-community-rs) · [HF `kernels-community-rs`](https://huggingface.co/kernels-community-rs) · [`NVlabs/curobo`](https://github.com/NVlabs/curobo) · [CUDA Tile IR Docs](https://docs.nvidia.com/cuda/tile-ir/latest/) · [cuTile Python Docs](https://docs.nvidia.com/cuda/cutile-python/) · [Compute Sanitizer Release Notes](https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html) *(also cross-checked `NVIDIA/cuda-rust`, `google-deepmind/mctx`, NVIDIA Warp `wp.Bvh`/`wp.HashGrid`/`wp.Volume`/`wp.tile`, FlashInfer `Cascade`, and CCCL 3.3.0 `DeviceSegmentedTopK` via web search)*.
