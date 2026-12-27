---
license: apache-2.0
tags:
  - kernel
  - cuda
  - rope
  - kv-cache
  - rust
  - cuda-oxide
---

# axial-rope-kv-rs

Fused **axial RoPE + pre-rotated K ring-cache append** for multi-layer
transformer rollouts. One launch rotates Q and K for `L` layers and writes the
rotated K directly into each layer's ring KV cache — no `torch.cat` roll copy,
no Python loop over layers.

**Status: development preview — NOT published to HF Kernel Hub.**
`build.toml`/`flake.nix` are scaffolded for `hf-kernel-builder` (Nix +
kernel-builder + HF auth are not provisioned yet). The verified artifact is a
plain `nvcc`-built `libaxial_rope_kv.so` driven by `ctypes`
(`verify_spark.py`), plus an alpha `cuda-oxide` Rust selftest binary.

## What it computes

For each layer `l` (per-layer pointer table, one CUDA launch):

- `q_out[l][b,h,n,2p:2p+2] = rot(q[l][b,h,n,2p:2p+2] (+bias_q[b,n]), cos_q[n], sin_q[n])`
- `k_out[l][b,h,n,2p:2p+2] = rot(k[l][b,h,n,2p:2p+2] (+bias_k[b,n]), cos_k[n], sin_k[n])`
- `cache[l][b,h,(ring_pos[b]+n/S) mod T, n mod S, d] = k_out[...]` — sentinel `ring_pos[b] < 0` skips the cache write.

All math is `fp32` internally; `fp32`/`fp16`/`bf16` I/O with RN conversion.
Duplicated-pair (interleaved `x0,x1`) rotation convention — matches
`reference/axial_rope_kv_ref.py`.

## Verified results (NVIDIA GB10, DGX Spark `sm_121a`, CUDA 13.0.88, torch 2.11.0+cu130)

- Parity: **7/7 PASS** vs PyTorch fp32 reference (fp32/fp16/bf16 x bias on/off + ring sentinel). `reports/axial_rope_gb10.json`, `reports/axial_rope_parity.json`.
- Benchmark (`L=7, B=128, Hq=Hkv=4, Nq=Nk=602, D=128, T=8, S=602, fp16`): **13.255 ms** median, ~**208.4 GB/s** effective (vs 75.2 ms Gate-0 Python seam).
- `compute-sanitizer` memcheck/racecheck/initcheck/synccheck: **0 errors** (`reports/san.json`, `reports/logs/`).

## Tracks

| Track | Path | Status |
|---|---|---|
| CUDA C++ fallback (verified) | `cuda/axial_rope_kv.cu` -> `build_spark.sh` | 7/7 parity, benchmarked, sanitizers clean |
| `cuda-oxide` Rust (alpha) | `src/main.rs` (`cargo oxide run --release`) | selftest: bitwise parity vs f32 reference incl. fp16/bf16 RNE emulation — see STATUS.md for run state |
| tvm-ffi / DLPack Python op | not wired | blocked on `tvm-ffi` availability |

## Usage (verified path)

```bash
bash build_spark.sh            # nvcc -arch=sm_121a -> build/libaxial_rope_kv.so
~/aimsenv/bin/python verify_spark.py --bench
```

Rust track (Spark only — pinned nightly + cargo-oxide 0.2.1):

```bash
source ~/.cargo/env && cargo oxide run --release
```

## Limitations

- Requires `D` even, `Nk % S == 0`, contiguous `[B,H,N,D]` layouts.
- Pointer-table ABI is `ctypes`-level; no `tvm-ffi`/`torch.library` wrapper yet.
- `cuda-oxide` track replaces the per-layer pointer table with stacked layer
  blocks (kernels take slices, not device pointer arrays) — same math, same
  single-launch fusion, different host ABI.
- fp16/bf16 NaN payloads collapse to canonical quiet NaN (bit-identical for
  all finite inputs, Inf preserved).
