# HF Kernel Hub page draft — branchrt-kernels
# Intended for the future Hugging Face Kernel Hub publication (Ryukijano namespace).
# NOTE: publication is gated on hf-kernel-builder/Nix toolchain — this page is a draft.

# branchrt-kernels

CUDA kernels for branched latent world-model rollouts: multi-layer KV-cache gather/scatter with int8 quantization, fused axial RoPE + cache append, and fused trajectory-risk reduction.

## Kernels

### `kv_slot_gather_scatter` (K1)

Single-launch gather/scatter over KV-cache slots across **all layers at once** — canonical 6D strided layout or independent per-layer pointer tables. Modes: identity (fp32/fp16/bf16, bitwise), `quant_i8_sym` (pack → int8 + fp32 scales), `dequant_i8_sym`. Sentinel `-1` slot skipping, int32/int64 indices, and a device-side validator rejecting out-of-bounds indices, duplicate write targets, and read/write alias overlap — before any data moves.

### `fused_axial_rope_kv_append`

Axial rotary position embedding fused with the KV-cache append, fp32/fp16/bf16, optional bias, ring-buffer positions with sentinel skipping.

### `traj_risk_reduce` (K2)

Fused per-branch reduction scoring candidate trajectories (L1 / L2 / cosine), with correct masked-NaN semantics: masked positions ignored, NaN in valid positions propagates.

## Validated performance

Steady-state medians; baselines are `torch.compile` (warmup excluded), not eager PyTorch.

| Kernel | L40S (`sm_89`) | H200 (`sm_90`) | vs. torch.compile (L40S) |
|---|---|---|---|
| K1 quant (contiguous, group 128) | 702–710 GB/s | pending re-run | **1.04× faster** |
| K1 dequant | 670–689 GB/s | **2,550–2,580 GB/s** | **1.03–1.06× faster** |
| K1 identity, 40-layer single launch | 652–674 GB/s | **2,190–2,538 GB/s** | n/a (multi-tensor topology) |
| RoPE + KV append | 674 GB/s | validated | — |
| K2 | 674 GB/s, 3.79 ms | validated | **1.80× faster** |

L40S figures are 75–80% of nominal memory bandwidth: these kernels are memory-roofline-bound.

## Correctness & safety evidence

- Parity vs. pure-Python reference: K1 **38/38**, RoPE **7/7**, K2 **11/11** — randomized shapes plus adversarial cases (NaN/Inf rows, prime lengths, non-contiguous strides, tail warps 1/31/32/33/65, sentinel slots, empty op lists).
- `compute-sanitizer` memcheck, racecheck, initcheck, synccheck: **0 errors, 0 hazards** on final binaries.
- Architectures: GB10 (`sm_121`), L40S (`sm_89`), H200 (`sm_90`).

## Scope & limitations

- The compile-competitive quant claim applies to the contiguous `group_size=128` fast path; other group sizes/layouts use a general fallback that is not yet claimed compile-competitive.
- dtype coverage: fp32/fp16/bf16 data, int8 quantized storage, fp32 scales.
- Rust (`cuda-oxide`) ports exist and pass sanitizers but are not yet at CUDA C++ performance parity; `cutile-rs` variant scaffolded (needs CUDA/tileiras ≥ 13.2).

## Reproduction

Verification harnesses, reference implementations, benchmark JSONs, sanitizer logs, and Slurm scripts: **github.com/Ryukijano/branchrt** (`crates/branchrt-kernels`, `reports/`).
