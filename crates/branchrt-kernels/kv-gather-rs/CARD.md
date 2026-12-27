# branchrt-kv-gather-rs (Kernel #1)

Single-launch, multi-layer `kv_slot_gather_scatter` for canonical 6D strided
KV/latent pools `[L, N_slots, H_kv, T, S, D]` plus a **pointer-table** variant
where each layer `l` is an independent device buffer (`src_ptrs[l]`/`dst_ptrs[l]`).

## Modes
- `identity` — bitwise-exact copy (fp32/fp16/bf16), vectorized 128-bit path
  (`kv_identity_vec16`, `kv_identity_vec16_ptrs`) + scalar `u32`/`u16` fallback.
- `quant_i8_sym` — symmetric per-group int8 quant; warp-per-group
  (`kv_quant_i8_sym_u16_warp`, G≥32) and small-group
  (`kv_quant_i8_sym_u16_small_group`, G<32) paths. `strict_finite` sets
  `err_flag[0] = ERR_NON_FINITE` on NaN/Inf groups; propagate mode writes
  `scale=NaN,q=0` / `scale=+Inf,q=±127`.
- `dequant_i8_sym` — scalar (`kv_dequant_i8_sym_u16`/`_f32`) and vectorized
  16-int8→16-fp16/bf16 path (`kv_dequant_i8_sym_u16_vec16`), the analogue of the
  C++ `k_dequant_i8_sym_vec16` (6.1x / ~238 GB/s on GB10).

## Guarantees
- Sentinel `-1` ops are no-ops; validator kernel `kv_validate_indices` reports
  `< -1` (2), OOB (4), duplicate `(dst_slot,dst_t)` (8), alias r/w (16) per-op.
- Indices are `i64` in this crate (the `.cu` also accepts `i32`).

## Backward
Device code is **forward-only** in v0.1.1. `identity_backward_host_f64` is a
deterministic fp64 host scatter-add inverse (spec §7.5); `quant`/`dequant` are
non-differentiable in v0.1.

## Status / gaps
See `reports/k1/STATUS.md`. tvm-ffi exports not yet wired (tvm-ffi absent on
Spark); `build.toml` targets the verified `.cu` fallback with identical ABI.
