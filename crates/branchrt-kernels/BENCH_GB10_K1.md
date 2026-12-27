# BranchRT K1 (`kv_slot_gather_scatter`) — GB10 Build, Parity, Sanitizer & Benchmark Report

> **Date:** 2026-12-25 UTC  
> **Host / GPU:** DGX Spark (`spark-1240-tailscale`), `aarch64-unknown-linux-gnu`, **NVIDIA GB10** (compute capability **`12.1`**, `.target sm_121a`), driver **`580.173.02`**  
> **Scope:** Strictly inside `D:\Projects\branchrt\crates\branchrt-kernels\` and `~/projects/branchrt/crates/branchrt-kernels/` (root `Cargo.toml`, `bench/`, `crates/branchrt-core/`, `docs/`, and `~/projects/cuda-oxide-demo` untouched).  
> **Raw JSON:** [bench_gb10_k1.json](bench_gb10_k1.json)

---

## 1. Exact Toolchain & Build Artifacts

| Component | Exact Verified Version / Flag |
|---|---|
| CUDA C++ compiler | `/usr/local/cuda-13.0/bin/nvcc` — `release 13.0, V13.0.88` (`Build cuda_13.0.r13.0/compiler.36424714_0`), `cuda_cccl 13.0.85` |
| `.cu` build flags | `-arch=sm_121a -O3 -lineinfo -std=c++17 -shared -Xcompiler -fPIC` (`build_spark.sh`) → `build/libkv_gather_scatter.so` (**`2.2M`**; 1 benign unused-constant warning `#177-D: DTYPE_BF16`) |
| `cuda-oxide` CLI & rev | `cargo-oxide 0.2.1`, `NVlabs/cuda-oxide` rev **`55fa80345539beebb59a657c2c4498cb591bf224`**, `cuda-core = "0.3.1"` |
| Rust toolchain (`kv-gather-rs`) | `nightly-2026-08-28` (`rustc 1.100.0-nightly (e457a7b0d 2026-08-27)`, LLVM `23.1.0`), `cargo oxide build --arch sm_121a --lineinfo` (`13.21s` release build, **`184M`** target dir) |
| Generated Rust PTX | `.version 8.8`, **`.target sm_121a`**, `.address_size 64` (`kv-gather-rs/kv_gather_rs.ptx`; entries: `kv_identity_vec16`, `kv_identity_u32`, `kv_identity_u16`, `kv_quant_i8_sym_u16_warp`) |
| Compute Sanitizer | `/usr/local/cuda-13.0/bin/compute-sanitizer` — `Version 2025.3.1.0 (build 36400806)` |
| Python / PyTorch (`~/aimsenv`) | Python `3.12.3`, **`torch 2.11.0+cu130`**, `cc=(12, 1)` |
| Unified RAM headroom | `109.88 GiB` available at start → `109.23 GiB` after benchmarks (floor: `>= 25 GiB`) |
| Disk headroom | `626G` free (`83%` used on `/`); K1 artifacts total `~186M` (`2.2M` `.so` + `184M` Rust `target/`) |

*(Note: `cargo-oxide 0.2.1` rejects `--release` as a top-level flag on `cargo oxide build` — release mode is the default, or pass `-- --release`. `build_spark.sh` was updated accordingly.)*

---

## 2. Correctness & Parity Results

### 2.1 CUDA C++ Fallback (`cuda/kv_gather_scatter.cu` vs `reference/kv_gather_scatter_ref.py`)
**Result: `38 / 38` checks PASSED** on GB10 (`verify_k1_spark.py`).

- **`identity` (6D `vec16` fast path):** bitwise `0-diff` (`torch.equal` on integer bit views) across `fp16`, `bf16`, `fp32` × `int32`, `int64`, including `-0.0`, `+0.0`, `±Inf`, `NaN`, and `-1` sentinels.
- **`identity` (scalar fallback):** bitwise `0-diff` at prime `D=13`, `S=17`, non-contiguous last dim (`stride(-1)=2`) across `fp16`/`bf16`/`fp32`, plus non-contiguous outer strides (`has_t=0` whole-slot copy) and empty ops (`N_ops=0`).
- **Multi-layer pointer-table `identity` (`8L` separate tensors, 1 launch):** bitwise `0-diff`.
- **Multi-layer pointer-table `quant_i8_sym` + `dequant_i8_sym` (`4L`, `G=32`):** `min_cos = 0.999977`.
- **`strict_finite` & device index validator:** `ERR_NON_FINITE` (`1`), clean duplicate `-1` sentinels (`0`), `< -1` (`ERR_NEG_INDEX`), OOB (`ERR_OOB_INDEX`), duplicate `(dst_slot, dst_t)` (`ERR_DUP_DST`), same-slot different-`t` allowed (`0`), aliased r/w overlap (`ERR_ALIAS_RW`), disjoint alias allowed (`0`).
- **Tail-warp sweep (`N_ops ∈ {1, 31, 32, 33, 65}`):** all bitwise exact.

Exact `quant_i8_sym` + `dequant_i8_sym` error bounds vs `fp64` reference (includes all-zero row `scale == 1.0, q == 0`, `-0.0` row, constant row `1.27`, `±Inf`, `NaN`, and untouched `-1` sentinel slot):

| Dtype / Group Size `G` | `scale_max_abs` | `max_q_lsb` (`@1LSB` count) | `deq_max_abs` | `min_cos` |
|---|---|---|---|---|
| `float16`, `G=128` (warp) | `0.00e+00` | `1` (`1`) | `0.00e+00` | `0.999952` |
| `float16`, `G=64` (warp) | `0.00e+00` | `1` (`2`) | `0.00e+00` | `0.999969` |
| `float16`, `G=32` (warp) | `0.00e+00` | `1` (`1`) | `0.00e+00` | `0.999979` |
| `float16`, `G=13` (small-group) | `0.00e+00` | `1` (`1`) | `0.00e+00` | `0.999979` |
| `bfloat16`, `G=128` (warp) | `0.00e+00` | `1` (`7`) | `0.00e+00` | `0.999949` |
| `bfloat16`, `G=64` (warp) | `0.00e+00` | `1` (`20`) | `0.00e+00` | `0.999970` |
| `bfloat16`, `G=32` (warp) | `0.00e+00` | `1` (`19`) | `0.00e+00` | `0.999976` |
| `bfloat16`, `G=13` (small-group) | `0.00e+00` | `1` (`6`) | `0.00e+00` | `0.999982` |
| `float32`, `G=128` (warp) | `0.00e+00` | `0` (`0`) | `0.00e+00` | `0.999949` |
| `float32`, `G=64` (warp) | `0.00e+00` | `0` (`0`) | `0.00e+00` | `0.999971` |
| `float32`, `G=32` (warp) | `0.00e+00` | `0` (`0`) | `0.00e+00` | `0.999981` |
| `float32`, `G=13` (small-group) | `0.00e+00` | `0` (`0`) | `0.00e+00` | `0.999983` |

*(The rare `1 LSB` differences in `fp16`/`bf16` occur solely at `.5` tie boundaries between GPU `fp32` `x * (1/scale)` and `fp64` `x / scale` reference arithmetic; `scale` and `dequant` match exactly at `0.00e+00`.)*

### 2.2 Native Rust `cuda-oxide 0.2.1` (`kv-gather-rs`)
**Result: `PASS`** — compiled cleanly on the **first attempt** with **zero errors and zero compiler warnings** (using pure bit-level IEEE `f16`/`bf16` → `f32` converters and magic-number round-to-nearest-even `rint_clamp_i8`, avoiding `libdevice` dependencies):
- `kv_identity_u32`: `0` mismatches (incl. `-0.0`, `±Inf`, `NaN` payload `0x7fc0_1234`, `-1` sentinel skip)
- `kv_identity_vec16`: `0` mismatches vs `kv_identity_u32`
- `kv_identity_u16`: `0` mismatches (`fp16`/`bf16` bitwise word copy)
- `kv_quant_i8_sym_u16_warp` (`bf16`, `G=32`, `2L`): `scale == 1.0` on all-zero row, `±Inf` → `±127`/`scale=inf`, `NaN` → `0`/`scale=nan`, finite round-trip `max_err = 0.005598` (`<= 0.5 * scale + 1e-5`).

---

## 3. Compute Sanitizer Results (All 8 Runs Clean — Exit Code `0`)

Run with `--target-processes all --error-exitcode 1` (vanilla `-lineinfo` builds; `--padding 256` on `memcheck`):

| Target | `memcheck --padding 256` | `racecheck` | `initcheck` | `synccheck` |
|---|---|---|---|---|
| **CUDA C++** (`libkv_gather_scatter.so`, 24-check compact suite covering all kernel templates) | `0 errors` | `0 hazards displayed (0 errors, 0 warnings)` | `0 errors` | `0 errors` |
| **Rust `cuda-oxide`** (`kv-gather-rs`) | `0 errors` | `0 hazards displayed (0 errors, 0 warnings)` | `0 errors` | `0 errors` |

---

## 4. Steady-State GB10 Benchmarks (`sm_121a`, Nominal `273 GB/s` Unified LPDDR5X)

All `.cu` timings use CUDA events (median / p10 / p90, synchronized around every trial). `MemAvailable` stayed `109.2–109.9 GiB` throughout.

### 4.1 Multi-Layer `identity` & Shared-Prefix `ctx=2` (Confirms Gate-0 Finding)

| Case | Shape / Layout | R+W GB | Median (ms) | p10–p90 (ms) | Eff. BW (GB/s) | Speedup vs Baseline |
|---|---|---:|---:|---:|---:|---:|
| `1B_40L_B32_torch_cat_roll` | 40 sep. layers, `B=32, H=4, T=8→roll, S=602, D=128` `fp16` | `12.625` | `59.640` | `59.52–60.36` | `211.69` | — *(allocates `+1×` transient)* |
| `1B_40L_B32_py_loop_slice_copy` | 40 sep. layers, single-slot `T=1` write (`slice.copy_`) | `1.578` | `7.061` | `7.03–7.62` | `223.51` | — |
| `1B_40L_B32_py_loop_index_copy` | 40 sep. layers, single-slot `T=1` write (`index_copy_`) | `1.578` | `7.011` | `7.00–7.47` | `225.09` | `1.00×` |
| **`1B_40L_B32_k1_ptrs_1launch`** | **40 sep. layers, 1 CUDA launch (`vec16` ptr-table)** | `1.578` | **`6.914`** | `6.86–7.28` | **`228.26`** | **`1.01×` vs `index_copy_`; `8.63×` vs `cat_roll`** |
| `1B_40L_B16_ctx2_py_expand_copy` | 40 sep. layers, shared prefix `N_src=1, T=2 → 16` slots | `0.838` | `4.263` | `4.25–4.78` | `196.68` | `1.00×` |
| **`1B_40L_B16_ctx2_k1_ptrs_1launch`** | **40 sep. layers, 1 launch `ctx=2` indirection** | `0.838` | **`4.149`** | `4.14–4.46` | **`202.08`** | **`1.03×`** |
| `1B_40L_6D_B16_T8_torch_index_copy` | 6D contiguous `[40,16,4,8,602,128]` `fp16` | `6.312` | `28.195` | `27.56–28.66` | `223.88` | `1.00×` |
| **`1B_40L_6D_B16_T8_k1_identity`** | **6D contiguous, 1 launch (`vec16`)** | `6.312` | **`27.590`** | `27.57–28.18` | **`228.79`** | **`1.02×`** |

### 4.2 Fused `quant_i8_sym` & `dequant_i8_sym` (Real Speedup!)

| Case | Shape / Layout | R+W GB | Median (ms) | p10–p90 (ms) | Eff. BW (GB/s) | Speedup vs Eager PyTorch |
|---|---|---:|---:|---:|---:|---:|
| `1B_40L_B32_T1_py_loop_quant_i8` | 40 sep. layers `fp16→int8+sc` (`G=128`) | `1.196` | `80.090` | `79.99–80.91` | `14.93` | `1.00×` |
| **`1B_40L_B32_T1_k1_ptrs_quant_i8`** | **40 sep. layers, 1 launch fused warp-quant** | `1.196` | **`6.763`** | `6.72–7.46` | **`176.84`** | **`11.84×`** |
| `1B_40L_B16_T1_py_eager_quant_i8` | 6D `[40,16,4,1,602,128]` `fp16→int8+sc` | `0.598` | `39.928` | `39.86–40.71` | `14.98` | `1.00×` |
| **`1B_40L_B16_T1_k1_quant_i8`** | **6D fused warp-quant (`G=128`)** | `0.598` | **`3.089`** | `3.08–3.48` | **`193.60`** | **`12.93×`** |
| `1B_40L_B16_T1_py_eager_dequant_i8` | 6D `int8+sc→fp16` (`G=128`) | `0.598` | `16.493` | `16.45–17.21` | `36.26` | `1.00×` |
| **`1B_40L_B16_T1_k1_dequant_i8`** | **6D fused scalar dequant (`G=128`)** | `0.598` | **`6.940`** | `6.89–7.44` | **`86.15`** | **`2.38×`** |
| `22M_24L_B32_T1_py_eager_quant_i8` | 6D `[24,32,4,1,602,128]` `fp16→int8+sc` | `0.718` | `48.041` | `48.00–48.82` | `14.94` | `1.00×` |
| **`22M_24L_B32_T1_k1_quant_i8`** | **6D fused warp-quant (`G=128`)** | `0.718` | **`3.752`** | `3.72–4.22` | **`191.25`** | **`12.80×`** |
| `22M_24L_B32_T1_py_eager_dequant_i8` | 6D `int8+sc→fp16` (`G=128`) | `0.718` | `19.620` | `19.42–20.10` | `36.57` | `1.00×` |
| **`22M_24L_B32_T1_k1_dequant_i8`** | **6D fused scalar dequant (`G=128`)** | `0.718` | **`8.319`** | `8.32–8.85` | **`86.25`** | **`2.36×`** |

### 4.3 Rust `cuda-oxide 0.2.1` vs CUDA C++ (`.cu`) Findings

| Dimension | `kv-gather-rs` (`cuda-oxide 0.2.1`) | `libkv_gather_scatter.so` (CUDA C++) |
|---|---|---|
| `identity` `vec16` GB10 BW (`40L, B=8, T=1`, `0.3945 GB` R+W) | **`222.72 GB/s`** (`1.7714 ms` wall clock around `stream.synchronize()`, 20 iters) — **81.6% of nominal 273 GB/s, 97.5% of `.cu` peak** | **`228.26–228.79 GB/s`** (`1.58–6.31 GB`, CUDA events) |
| Compiler maturity on `sm_121a` | Compiled **cleanly first try** (`13.21s`, zero warnings) for `u32`, `u16`, `vec16`, AND warp-per-group `bf16` `quant_i8_sym` (`any_sync` + `shuffle_xor_f32_sync` + `DisjointSlice`) | Compiled cleanly (`-O3 -lineinfo`), 1 benign unused-constant warning |
| Missing / pending parity items | Not yet implemented in Rust crate: pointer-table multi-layer entry, `dequant_i8_sym`, device `k_validate_indices`, small-group `G < 32`, `atomicOr` `strict_finite` flag, and `cdylib`/`tvm-ffi` Python export | Complete (`38/38` checks via `ctypes` zero-copy DLPack-ready raw pointers) |
| Packaging gap | `hf-kernel-builder`, `nix`, `tvm-ffi` not yet installed on Spark `PATH` | Same (`ctypes` works immediately with zero `libtorch` dependency) |

---

## 5. Key Takeaways & Next Optimization / Gate-7 Gaps

1. **Gate-0 verdict validated with hard GB10 numbers:**
   - Pure **`identity`** gather/append matches PyTorch `index_copy_`/`slice_copy` within **`1.01–1.03×`** (`~225–229 GB/s`, already saturating GB10's practical LPDDR5X ceiling). The real gain on `identity` is **replacing `torch.cat` roll (`8.63×` faster + removes `+1× KV` transient!)**.
   - **Fused `quant_i8_sym`** is a clear standalone win: **`11.84–12.93×`** over eager PyTorch (`177–194 GB/s` vs `15 GB/s`!).
2. **Easy v0.1.1 win identified in `k_dequant_i8_sym`:** Currently scalar `1 B` load + `d / group_size` div hits **`86.2 GB/s`** (`2.36–2.38×` vs eager). Vectorizing to `uchar4`/`uint4` + `half2`/`__nv_bfloat162` + power-of-2 shift should lift `dequant_i8_sym` to `~190–225 GB/s` (**`~5–6×` vs eager PyTorch!**).
3. **Remaining items before HF Hub publication (7-point gate #5/#6/#7):**
   - Benchmark vs **`torch.compile`** (and FlashInfer `append_paged_kv_cache` on linear subset).
   - Run **gradcheck** in `fp64` for `identity` backward (inverse scatter-add).
   - Replicate verification + benchmarks on **Aire (`sm_89`)** and **Calder (`sm_90`)**.
   - Port `dequant_i8_sym` + pointer-table + `tvm-ffi` binding into `kv-gather-rs` once `hf-kernel-builder` / `tvm-ffi` are available.
