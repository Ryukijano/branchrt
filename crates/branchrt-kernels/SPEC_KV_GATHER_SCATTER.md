# Kernel #1 Spec: `kv_slot_gather_scatter` (with optional row-wise `quant_i8_sym`)

> **Crate path:** `D:\Projects\branchrt\crates\branchrt-kernels\` (standalone, zero dependency on `branchrt-core` / runtime)  
> **Status:** Specification + FP64-accurate Python reference & pytest suite (NO GPU `.rs`/`.cu` implementation written yet; gated on Gate-0 profiling).  
> **Toolchain pins:** See [TOOLCHAIN_PINS_SPARK.md](TOOLCHAIN_PINS_SPARK.md) — **verified live on DGX Spark (`spark-1240-tailscale`)**.

---

## 1. Purpose & Non-Redundancy

Eliminates full-buffer KV/latent cloning and ring-roll transient allocations (`+1× KV` = `+23.5 GiB` at 1B RoboJEPA `B=64`, OOM at `B=128`; `aten::cat` + KV `copy_` + `gather` in `t0_speed`). Moves/remaps multiple transformer layers in **one** kernel launch using an indirect slot table, with optional symmetric per-group `int8` compression/decompression along `D`.

Unlike FlashInfer's `append_paged_kv_cache` (linear 1D LLM sequences tied to attention layout), this is a **framework-agnostic, standalone DLPack/`tvm-ffi` op** supporting multi-layer branching Copy-on-Write (`src_slot → dst_slot`), ring-slot indexing (`src_t → dst_t`), sentinel skipping (`-1`), and inline row-wise `int8` slot quantization.

---

## 2. Exact Mathematical Specification

### 2.1 Tensor Layout
Canonical 6D layout (single-time latent pools use `H_kv=1, T=1`):
- `src`: `[L, N_src_slots, H_kv, T_src, S, D]`
- `dst`: `[L, N_dst_slots, H_kv, T_dst, S, D]`
- Index vectors (1D, contiguous, `int32` or `int64`, length `N_ops`):
  - `src_slot[N_ops]`, `dst_slot[N_ops]`
  - Optional `src_t[N_ops]`, `dst_t[N_ops]` (both provided **or** both `None`; when both `None`, `T_src == T_dst` is required and all `t ∈ [0, T)` are copied).
- Optional scale tensors (for `quant_i8_sym` / `dequant_i8_sym`):
  - `dst_scales`: `fp32`, `[L, N_dst_slots, H_kv, T_dst, S, D // G]`
  - `src_scales`: `fp32`, `[L, N_src_slots, H_kv, T_src, S, D // G]`
  - where group size `G = group_size` (default `G = D`, whole row), requiring `G > 0` and `D % G == 0`.

### 2.2 Sentinel & Disjoint-Destination Contract (Mandatory)
1. **Valid range:** Every index must satisfy `-1 <= idx < extent` for its dimension (`N_src_slots`, `N_dst_slots`, `T_src`, `T_dst`). Any index `< -1` or `>= extent` **must raise `ValueError`**.
2. **Sentinel `-1` (skip):** For operation `i ∈ [0, N_ops)`:
   - If `src_slot[i] == -1` OR `dst_slot[i] == -1` (or, when provided, `src_t[i] == -1` OR `dst_t[i] == -1`), operation `i` is a **no-op**: neither `src` is read nor `dst` / `dst_scales` is written.
3. **Disjoint destinations:**
   - When `src_t`/`dst_t` are provided: all active `(dst_slot[i], dst_t[i])` pairs MUST be **pairwise distinct**. Duplicate active writes are **rejected with `ValueError`** (never silently racing!).
   - When `src_t`/`dst_t` are `None`: all active `dst_slot[i]` MUST be **pairwise distinct**.
4. **Same-storage aliasing:**
   - If `src` and `dst` share backing storage (even via different views/offsets/strides), active source coordinates `(src_slot[i], src_t[i])` and active destination coordinates `(dst_slot[i], dst_t[i])` MUST be disjoint (or storage byte ranges disjoint). Otherwise **reject with `ValueError`**.
   - Note: `dst` and `dst_scales` must never alias `src` or each other.
5. **CUDA runtime enforcement:** Rust host launch validates shapes, dtypes, alignment, and (in debug/checked mode `validate_disjoint=True`) disjointness on host or via explicit device checker flag `err_out: int32[1]` before/during launch; release unchecked mode requires caller-proven `DisjointSlice` ownership.

### 2.3 Modes $\mathcal{C}$
For each active op `i`, layer `l ∈ [0, L)`, head `h ∈ [0, H_kv)`, time `t` (selected or loop `0..T-1`), token `s ∈ [0, S)`, dim group `g ∈ [0, D/G)`, element `d ∈ [g*G, (g+1)*G)`:

1. **`identity`** (`src.dtype == dst.dtype ∈ {fp32, fp16, bf16}`):
   $$\mathrm{dst}[l, \mathrm{dst\_slot}[i], h, t_{\mathrm{dst}}, s, d] = \mathrm{src}[l, \mathrm{src\_slot}[i], h, t_{\mathrm{src}}, s, d]$$
   Bit-exact copy preserving `-0.0`, subnormals, `±Inf`, and `NaN` payloads.

2. **`quant_i8_sym`** (`src.dtype ∈ {fp32, fp16, bf16}`, `dst.dtype == int8`, `dst_scales.dtype == fp32`):
   Compute group max-abs in `fp32` (reference computes in `fp64`):
   $$a_g = \max_{d \in g} |x_d|$$
   - **All-zero row / group ($a_g = 0$):** set $s_g = 1.0$ (never `0.0`, avoiding `0/0` NaN), $q_d = 0$.
   - **Finite non-zero group ($0 < a_g < \infty$):**
     $$s_g = a_g / 127.0, \qquad q_d = \mathrm{clamp}\!\left(\mathrm{rint}(x_d / s_g),\; -127,\; 127\right)$$
     where `rint` is IEEE-754 round-to-nearest-even (`torch.round` / `rintf`).
   - **Non-finite group (`nan_policy`):**
     - If `strict_finite=True`: raise `ValueError` (device sets `err_out[0] |= 1`).
     - If `strict_finite=False` (default `"propagate"`):
       - Any `NaN` in group → `s_g = NaN`, `q_d = 0` for all `d ∈ g` (avoids UB float→int8 cast).
       - Else any `±Inf` in group → `s_g = +Inf`, `q_d = +127` for `+Inf`, `-127` for `-Inf`, `0` for finite elements.

3. **`dequant_i8_sym`** (`src.dtype == int8`, `src_scales.dtype == fp32`, `dst.dtype ∈ {fp32, fp16, bf16}`):
   $$\hat{x}_d = \mathrm{cast}_{\mathrm{dst}}\!\left(\mathrm{float}(q_d) \cdot s_g\right)$$
   Computed in `fp32` on GPU (`fp64` in reference). Note: if `s_g` is `NaN`, outputs `NaN`; if `s_g` is `+Inf`, `+127 → +Inf`, `-127 → -Inf`, `0 → NaN` (IEEE `0 * inf`) unless masked upstream.

4. **Ring-buffer convenience (`kv_ring_slot_append`):**
   Given `kv_new: [L, N_active, H_kv, 1, S, D]`, `dst_slots[N_active]`, and `ring_pos[N_active]`, delegates directly to `kv_slot_gather_scatter` with `src_slot = arange(N_active)`, `src_t = zeros(N_active)`, `dst_slot = dst_slots`, `dst_t = ring_pos % T_dst` (preserving `-1` sentinels in `dst_slots` and rejecting negative `ring_pos` except `-1` sentinel if explicitly allowed).

---

## 3. Shapes, Dtypes, Strides & ABI

- **Last dimension `D`:** CUDA vectorized fast path (`uint4` / 128-bit load-store) requires `stride(-1) == 1`, 16-byte aligned base pointers, and:
  - `D % 8 == 0` for `fp16` / `bf16`
  - `D % 4 == 0` for `fp32`
  - `D % 16 == 0` for `int8`
  - Misaligned or `stride(-1) != 1` inputs execute a scalar-width exact fallback (no silent host copy!).
- **Leading dimensions `[L, N_slots, H_kv, T, S]`:** Arbitrary non-negative `i64` strides accepted (supports sliced/transposed views zero-copy).
- **Indices (`src_slot`, `dst_slot`, `src_t`, `dst_t`):** Contiguous 1D (`stride == 1`), `int32` or `int64`.
- **ABI:** Zero-copy DLPack `TensorView` via `tvm-ffi` (stream-ordered on current CUDA stream, zero implicit allocations, zero CPU syncs).
- **Error policy:** Shape/dtype/alignment/aliasing/disjointness violations raise explicit `ValueError` (never silent CPU fallback).

---

## 4. Implementation Track, Pinned Toolchain & Fallback

### Primary Track: `cuda-oxide` (SIMT) — pinned to Spark's verified demo pins
Directly reuses DGX Spark's prebuilt `librustc_codegen_cuda.so` and verified `sm_121a` target (see [TOOLCHAIN_PINS_SPARK.md](TOOLCHAIN_PINS_SPARK.md)):
- **`rust-toolchain.toml`:** `channel = "nightly-2026-08-28"`, components `["rust-src", "rustc-dev", "rust-analyzer", "clippy", "rustfmt", "llvm-tools"]` (`rustc 1.100.0-nightly (e457a7b0d 2026-08-27)`, LLVM `23.1.0`).
- **`cargo-oxide` / git deps:** `cargo-oxide 0.2.1`, `https://github.com/NVlabs/cuda-oxide.git` pinned to rev **`55fa80345539beebb59a657c2c4498cb591bf224`** (`cuda-device 0.2.1`, `cuda-host 0.2.1`, `cuda-macros 0.2.1`).
- **Host runtime crate:** `cuda-core = "0.3.1"`.
- **Target CUDA toolkit on Spark:** **`/usr/local/cuda-13.0/bin/nvcc` (`V13.0.88`)**, PTX `.version 8.8`, **`.target sm_121a`** (GB10; do NOT target `sm_100` — GB10 has no `tcgen05`/TMEM/WGMMA/clusters).
- **Rust kernel contract:** `#[launch_bounds(256)]`, `DisjointSlice<T>` for destination slots, warp-shuffle `fmaxf` reduction for `quant_i8_sym`, 128-bit vectorized coalesced loads/stores when aligned.

### Fallback Track: CUDA C++ (`.cu`)
Required side-by-side fallback compiled with `/usr/local/cuda-13.0/bin/nvcc` (Spark: `-arch=sm_121a`, Aire: `-arch=sm_89`, Calder: `-arch=sm_90`) exposing the **identical** `tvm-ffi` symbol signature. Used if:
- `cuda-oxide` hits PTX lowering bugs on `sm_89`/`sm_90`/`sm_121a`,
- `int8`/bf16 intrinsics or scoped atomics emit suboptimal codegen vs `.cu`,
- `hf-kernel-builder` Nix builds cannot hermetically consume the pinned nightly `cargo-oxide` plugin.

---

## 5. Numerical Tolerances

| Mode / Dtype | Max Abs Error | Max Rel Error | Additional Check |
|---|---|---|---|
| `identity` (`fp32`/`fp16`/`bf16`) | **`0.0`** (bitwise exact) | **`0.0`** | Exact bit-pattern match incl. `-0.0`, subnormals, `±Inf`, NaN |
| `quant_i8_sym` (`fp32`/`fp16`/`bf16 → int8`) | Scale: `1e-6` abs / `1e-5` rel | `q`: `|q_gpu - q_ref| ≤ 1` LSB at `.5` ties only | Exact `0` mismatches for well-separated values; zero group → `scale=1.0, q=0` |
| `dequant_i8_sym` (`int8 → fp32`/`fp16`/`bf16`) | `fp32`: `1e-6`; `fp16`: `2e-3`; `bf16`: `2e-2` | `fp32`: `1e-5`; `fp16`: `1e-3`; `bf16`: `1e-2` | Exact match to `cast_dst(fp64(q) * fp64(scale))` within 1 ulp |
| Full round-trip `x → int8 → x̂` ($x \sim \mathcal{N}(0,1)$) | $\le \frac{1}{2} s_g + \mathrm{ulp}_{\mathrm{out}}$ (`≤ 2e-2` typical for $|x| \le 2.5$) | `≤ 2e-2` (for $|x| > 0.5$) | Cosine similarity **`≥ 0.9995`** per active row |

---

## 6. Expected Roofline Regime (Analytical)

| Workload | Arithmetic Intensity $I$ | H200 NVL (`4,800 GB/s`, $I^*_{\mathrm{FP32}}=12.5$) | L40S (`864 GB/s`, $I^*_{\mathrm{FP32}}=106.0$) | GB10 (`273 GB/s`, $I^*_{\mathrm{FP32}}=113.6$) |
|---|---|---|---|---|
| `identity` (`fp16`, 4 B/elem) | **`0.0 FLOP/B`** | Strictly BW-bound | Strictly BW-bound | Strictly BW-bound |
| `dequant_i8_sym` (`~3.03 B/elem`) | **`~0.33 FLOP/B`** | Strictly BW-bound | Strictly BW-bound | Strictly BW-bound |
| `quant_i8_sym` (`~3.03 B/elem`) | **`~1.98 FLOP/B`** | Strictly BW-bound | Strictly BW-bound | Strictly BW-bound |

*(1B RoboJEPA `B=64`, `23.516 GiB` KV: single-slot append cuts ideal 80%-BW traffic from `50.5 GB` to `6.31 GB` — **8× reduction**: ~13.2→1.64 ms H200 NVL, ~73.1→9.13 ms L40S, ~231.2→28.9 ms GB10.)*

---

## 7. Exact 7-Point Publication Gate

All 7 checks must pass before publishing to Hugging Face Hub or claiming a speedup:

1. **Math reference:** [reference/kv_gather_scatter_ref.py](reference/kv_gather_scatter_ref.py) (`fp64` internal quantization math, sentinel skipping, disjoint & aliasing validator).
2. **Randomized + adversarial tests:** [reference/test_kv_gather_scatter_ref.py](reference/test_kv_gather_scatter_ref.py) — empty (`N_ops=0`), `L=1` & `L=40`, prime `S` / `D` (`17`, `601`, `127`, `13`), non-contiguous strides (transposed/sliced leading dims + non-contiguous `D`), all-zero/constant/subnormal/`-0.0`/`±Inf`/`NaN` rows, negative sentinel slots (`-1`), invalid `< -1` / OOB rejection, duplicate `(dst_slot, dst_t)` rejection, same-storage overlap rejection, `int32`/`int64` indices, `group_size` sweeps, `quant_i8_sym` round-trip tolerances, and `kv_ring_slot_append` wraparound. Run the identical suite against the compiled CUDA kernel once Gate-0 passes.
3. **Compute Sanitizer** (`/usr/local/cuda-13.0/bin/compute-sanitizer` on Spark; vanilla `-lineinfo` binary for `racecheck`/`initcheck`/`synccheck`, `--padding 256` for `memcheck`, `--error-exitcode 1 --target-processes all`):
   - `memcheck --padding 256` → `ERROR SUMMARY: 0 errors`
   - `racecheck` (for `quant_i8_sym` warp/SMEM reduction) → `ERROR SUMMARY: 0 errors`
   - `initcheck` (unwritten scale/padding slots) → `ERROR SUMMARY: 0 errors`
   - `synccheck` (early-exiting sentinel `-1` threads vs active warp lanes) → `ERROR SUMMARY: 0 errors`
4. **Numerical tolerances:** Enforce §5 across `fp32`, `fp16`, `bf16`, and `int8` codec.
5. **Gradcheck:** `identity` mode backward = inverse scatter-add (deterministic `fp64` accumulation when multiple `dst` branches read the same `src` slot); verify `torch.autograd.gradcheck` in `fp64` on `[L=2, N=6, H=2, T=3, S=4, D=8]`. `quant_i8_sym` / `dequant_i8_sym` explicitly documented as **non-differentiable** in v0.1.
6. **Multi-arch benchmarks (≥2 arches; target Spark GB10 + Aire L40S + Calder H200 NVL):** Steady-state CUDA-event latency, effective GB/s, peak VRAM (`max_memory_allocated` & `reserved`) vs (a) PyTorch eager `torch.cat` + `index_select`/`copy_`, (b) `torch.compile(max-autotune-no-cudagraphs)`, (c) Python single-slot ring buffer without fusion, and (d) FlashInfer `append_paged_kv_cache` (on linear layout subset).
7. **Reproducible artifact:** Pinned `rust-toolchain.toml` (`nightly-2026-08-28`), `Cargo.lock` (`cuda-oxide#55fa8034...`, `cuda-core 0.3.1`), `build.toml` (CUDA `13.0.88`, `tvm-ffi` version), git SHA, exact benchmark command, and raw JSON results committed alongside the crate.
