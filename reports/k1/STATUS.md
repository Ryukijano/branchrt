# K1 `kv-gather-rs` — Status (v0.1.1 dev slice)

> **Date:** 2026-12-25 UTC · **Host/GPU:** DGX Spark (`spark-1240-tailscale`), NVIDIA GB10 `sm_121a`, CUDA 13.0.88
> **Scope:** only `crates/branchrt-kernels/kv-gather-rs/**` + `reports/k1/**`. No other packages, root manifests, or shared `.cu`/reference/verify files touched. No GPU work ran locally.

## What was built

`kv-gather-rs` split into **library + thin bin** (`src/lib.rs` ~1950 lines; `src/main.rs` calls `kv_gather_rs::selftest()`). New device kernels added to the existing `u32`/`u16`/`vec16` identity + warp-quant subset:

| Kernel | Mirrors `.cu` | Notes |
|---|---|---|
| `kv_validate_indices` | `k_validate_indices` | per-op flags → `errs[i]`, host ORs (no atomics). NEG(2)/OOB(4)/DUP(8)/ALIAS(16) |
| `kv_quant_i8_sym_u16_warp` *(extended)* | `k_quant_i8_sym_warp` | now takes `strict_finite` + `err_flag` (monotone write of `ERR_NON_FINITE`) |
| `kv_quant_i8_sym_u16_small_group` | `k_quant_i8_sym_small_group` | 1 thread/group, `G<32` |
| `kv_dequant_i8_sym_u16` / `_f32` | `k_dequant_i8_sym` | scalar i8→fp16/bf16/fp32; pure bit-level RNE encoders (no libdevice) |
| `kv_dequant_i8_sym_u16_vec16` | `k_dequant_i8_sym_vec16` | 16×i8 load → 8×u32 (16 fp16/bf16, 32 B) store per thread |
| `kv_identity_vec16_ptrs` | `k_identity_vec16<USE_PTRS>` | multi-layer **pointer-table**: layer base addrs from `src_ptrs[l]`/`dst_ptrs[l]` (`i64` device arrays via `DeviceBuffer::cu_deviceptr()`) |

Host API (lib.rs): `validate_indices_host` (deterministic host validator), `identity_backward_host_f64` (deterministic fp64 inverse scatter-add — **documented forward-only device status**; spec §7.5 tolerances for quant/dequant non-differentiable).

Packaging scaffold added: `build.toml`, `flake.nix`, `CARD.md`, `tests/test_kv_gather_scatter.py`, `benchmark/bench.py` — kernels-community-rs conventions; **`build.toml` targets the verified `.cu` fallback ABI** (tvm-ffi absent on Spark, Nix/kernel-builder not installed — scaffold never evaluated).

## Remote build & test evidence (`cargo oxide build --arch sm_121a --lineinfo`)

- **Build:** release `3.32s`, zero warnings (after 2 `unused_mut` fixes). `kv_gather_rs.ptx`: `.version 8.8`, `.target sm_121a`, **10 kernel entries**.
- **Selftest:** `{"status":"PASS","id_u32_err":0,"id_vec16_err":0,"id_u16_err":0,"ptr_id_err":0,"quant_bf16_max_err":0.005598,"small_group_err":0,"validator_flags":30,"dequant_err":0,...}` — all new paths verified on-device: pointer-table identity exact, small-group G=13 quant vs host model, validator flags match `validate_indices_host` bit-for-bit, dequant scalar+vec16 exact fp16-bit match vs host RNE model, `strict_finite` sets `ERR_NON_FINITE`.
- **Sanitizers (all 4 clean on the full selftest):**
  - `memcheck` → `ERROR SUMMARY: 0 errors`
  - `racecheck` → `0 hazards displayed (0 errors, 0 warnings)`
  - `synccheck` → `ERROR SUMMARY: 0 errors`
  - `initcheck` → `ERROR SUMMARY: 0 errors`
- **Micro-bench (steady-state, same 40L×B8×H4×S602×D128 fp16 shape):**
  - `kv_identity_vec16`: **2.078 ms, 189.9 GB/s** (0.395 GB R+W)
  - `kv_dequant_i8_sym_u16_vec16`: **1.751 ms, 170.8 GB/s** (int8→fp16, ~3 B/elem + scales)

## Remaining gaps (NOT parity with the `.cu` 38/38 track)

1. **No full pytest parity run** against `reference/test_kv_gather_scatter_ref.py` for the Rust kernels — selftest coverage is a subset (no int32 indices, no non-contiguous-D, no T_copy>1 in quant, no N_ops=0, no fp32-quant warp path, no `kv_ring_slot_append`).
2. **int8→fp16 vec16 = 170.8 GB/s vs `.cu` 238 GB/s** — Rust path is ~28% slower; likely byte-extraction vs `int4`+`__floats2half2_rn` codegen. Not tuned.
3. **Pointer-table coverage is identity-vec16 only** — no ptrs variant for quant/dequant/scalar paths.
4. **No device atomics** — validator writes per-op flags (host reduce); `err_flag` uses monotone constant write. `ERR_ALIAS_RW` only covers same-slot/t overlap, not byte-range aliasing (same as `.cu`).
5. **tvm-ffi exports not wired** (tvm-ffi missing on Spark); `build.toml`/`flake.nix` are unevaluated scaffolds; `hf` not logged in — nothing published.
6. **Backward is host-side fp64 only** — no device autograd; forward-only documented.
7. `quant_i8_sym` still u16-input only (no fp32 input path, no vec16 quant store path).

## Blockers

- No Nix/`hf-kernel-builder`/`tvm-ffi` on Spark (per TOOLCHAIN_PINS §4) → packaging is scaffold-only.
- `cuda-oxide` lacks atomic intrinsics exposure in the pinned rev → validator/err_flag designed around per-op/per-flag monotone writes.

## Next actions

1. Run `verify_k1_spark.py`-style pytest suite against Rust kernels once a torch-callable shim exists (needs tvm-ffi or a small ctypes launcher around a driver-API export).
2. Tune `kv_dequant_i8_sym_u16_vec16` toward 238 GB/s (inspect SASS: byte extraction vs `v4` loads; consider 4 threads/64B or wider stores).
3. Add ptrs variants for quant/dequant if multi-buffer layers are needed.
4. Evaluate `build.toml`/`flake.nix` on a Nix-equipped host when publishing is authorized.
