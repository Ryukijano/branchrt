---
license: apache-2.0 OR mit
tags:
  - cuda
  - kernels
  - kv-cache
  - world-models
  - int8-quantization
  - branching-rollouts
---

# `branchrt_kv_gather` (BranchRT K1)

Single-launch multi-layer **KV slot gather/scatter** with optional symmetric group-wise `int8` quantization, `-1` sentinel skipping, and device-side bounds / duplicate-dst / alias validation for **branched world-model rollouts**.

Built for the [Hugging Face Kernels](https://github.com/huggingface/kernels) ecosystem (`kernel-builder` edition 6, dynamic `TORCH_EXTENSION_NAME` namespace registration so multiple versions coexist safely in one Python process).

> **Status: ATen binding compiled & verified on DGX Spark GB10 (`sm_121a`, `torch 2.11.0+cu130`, CUDA `13.0.88`) — not yet built with Nix/`kernel-builder` or published to the Hugging Face Hub.**

## Why this kernel exists (Upstream Audit)

Per `integrations/hf_kernels/UPSTREAM_AUDIT_2026-12-28.md`:
- Use **FlashInfer** / **vLLM** for standard 1D RoPE + paged LLM KV append.
- Use **`torch.index_copy_`** / slice `copy_` for single-layer copies.
- Use **`branchrt_kv_gather`** when you need **all three together** in a single launch:
  1. `L`-layer heterogeneous pointer-table dispatch (`kv_slot_gather_scatter_ptrs`).
  2. Sentinel `-1` skip + device-side alias/dup-dst/OOB validator (`ERR_NEG_INDEX | ERR_OOB_INDEX | ERR_DUP_DST | ERR_ALIAS_RW`).
  3. Symmetric group-wise `int8` pack/unpack directly across branching slots (`ctx=2` prefix broadcast + CoW scatter).

## Verified evidence (2026-12-28)

### Correctness & memory safety (scoped exactly as run)

| Architecture | Parity | Sanitizers actually run |
|---|---|---|
| GB10 (`sm_121`) | **38/38** | `memcheck`, `racecheck`, `initcheck`, `synccheck`: 0 errors / 0 hazards |
| L40S (`sm_89`) | **38/38** | job `10234204` compact 27/27, all 4 tools: 0 errors / 0 hazards |
| H200 (`sm_90`) | **38/38** | job `1427560` **`memcheck` only** (compact 27/27, 0 errors); other 3 tools not run |

### Bandwidth highlights

- **Aire L40S (job `10234184`, vs `torch.compile`, `torch 2.11.0+cu126`):**
  - Contiguous `group_size=128` quant (1B/22M shapes): **702–710 GB/s** (`1.04×` vs `torch.compile` `672–682 GB/s`).
  - Dequant: **670–689 GB/s** (`1.03–1.06×` vs `torch.compile` `651–654 GB/s`).
  - Separate-layer pointer-table quant: **706.5 GB/s** vs `707.8 GB/s` compiled loop (`0.998×` parity).
- **Calder H200 (job `1427560`, `torch 2.8.0+cu126`, no `torch.compile` baseline — missing `Python.h`):**
  - Optimized `quant_i8` (`group_size=128`): **665–684 GB/s** (`1.66–1.77×` vs pre-opt `1387192`, ~14% of 4.8 TB/s HBM3e — optimization headroom remains).
  - Pointer-table single-launch identity: **2,187 GB/s** (`1.90×` vs `py_loop_index_copy`, `1.56×` vs `py_loop_slice_copy`).
  - 6D identity gather: **2,536 GB/s** (`2.18×` vs `torch.index_copy`).
  - Dequant: **2,531–2,572 GB/s** (`52.7–53.6%` of peak).

## Scope limits

- Compile-competitive quant speedup applies strictly to the contiguous `group_size=128` fast path.
- `torch.compile` baselines on H200 (`1427560`) failed due to missing `Python.h` headers; re-runs are pending with aligned software stacks.
- No Nix/`kernel-builder` artifact is uploaded to the Hub yet.

## License

Dual-licensed under `Apache-2.0 OR MIT`.
