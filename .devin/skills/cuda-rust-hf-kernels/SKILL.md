---
name: cuda-rust-hf-kernels
description: Build, verify, benchmark, and package native Rust CUDA kernels (cutile-rs, cuda-oxide) with CUDA C++/Triton fallbacks for Hugging Face Kernel Hub (hf-kernel-builder, kernels-community-rs, tvm-ffi, DLPack) across GB10 (sm_121), H200 (sm_90), and L40S (sm_89).
---

# CUDA Rust & Hugging Face Kernel Workflow

Use this workflow whenever writing, porting, verifying, benchmarking, or publishing standalone GPU kernels in Rust (`NVIDIA/cuda-rust`: `cutile-rs`, `cuda-oxide`) or packaging them for Hugging Face Kernel Hub (`hf-kernel-builder` / `kernels-community-rs`).

## 1. Pick the Right Track (Do Not Over-Engineer)

| Need | Track | Toolchain / Compilation | Fallback |
|---|---|---|---|
| Structured tensor/tile ops, fused reductions, projections, GEMM-like work | **`cutile-rs`** (start here) | Stable Rust (1.89+) -> JIT via CUDA Tile IR -> cubin | Triton (`@triton.jit`) |
| Low-level SIMT, warp shuffles, custom shared-memory compaction, gather/scatter, atomics | **`cuda-oxide`** | Custom `rustc` codegen -> Pliron IR -> LLVM IR -> PTX (pin channel; preview Lean 4 proofs optional) | CUDA C++ (`.cu` / CUTLASS) |
| Unsupported compiler feature, dynamic control flow, or missing arch lowering | **CUDA C++ / Triton** | Standard `nvcc` / Triton | Keep identical math reference & Python ABI |

Pin CUDA Toolkit version (CUDA 13+ for current HF Rust CUDA builds), Rust toolchain (`rust-toolchain.toml`), and target architectures explicitly.

## 2. Target Architecture Matrix

- **DGX Spark (GB10, `sm_121`, ARM64):** Unified memory (273 GB/s nominal BW). Check bandwidth vs compute carefully; pair with `dgx-monitor` and `blackwell-sm121-targeting-gb10`.
- **Calder (H200 NVL, `sm_90`, x86-64):** High-BW HBM3e; use WGMMA/TMA where applicable; pair with `hopper-flashattention-3`.
- **Aire (L40S, `sm_89`, x86-64):** Discrete PCIe Ada GPU; compatibility and portability check; pair with `ada-l40s-optimization`.

Always classify every kernel via roofline (`P_attainable = min(P_peak, BW * I)`) per architecture—never assume H200 optimum transfers to GB10.

## 3. Interoperability & Packaging

- Prefer zero-copy **DLPack** / **`tvm-ffi`** boundaries (mirroring `huggingface/kernels-community-rs`) or **PyO3 + Maturin** when exposing a full Rust runtime.
- Package standalone ops with **`hf-kernel-builder`** (ABI3 Python compatibility, reproducible Nix/Cargo build) under your own Hub namespace (`<user>/<kernel-pkg>`) before proposing upstream PRs to `kernels-community-rs`.
- Keep runtime/state-management logic out of standalone kernel crates so users can `get_kernel(...)` without installing an entire runtime.

## 4. Mandatory Publication Gate (Every Kernel)

Do not publish or claim a speedup until all seven pass:

1. **Math reference:** Clear FP64/FP32 reference implementation in Python or Rust.
2. **Correctness tests:** Randomized + edge-case + adversarial shapes/strides (empty, non-contiguous, prime lengths, tail warps, NaN/Inf handling).
3. **Sanitizers:** Clean run under `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`, `synccheck`; pair with `compute-sanitizer-diagnose-cuda-bugs`).
4. **Numerical tolerances:** Documented max abs/rel error per dtype (FP32, BF16, FP16, INT8/FP8).
5. **Gradients (if differentiable):** Finite-difference or PyTorch autograd gradcheck against reference.
6. **Benchmarks:** Steady-state latency + effective GB/s or TFLOP/s + peak VRAM vs PyTorch eager, `torch.compile`, and closest library (Warp / cuRobo / Triton / CUTLASS) across at least two GPU architectures.
7. **Reproducible artifact:** Pinned commit/toolchain, versioned build, and reproducible benchmark command/JSON saved alongside code.

## 5. Safety & Boundaries

- Never commit credentials/HF tokens; use Turnstone/HF login flows.
- Respect CUDA Rust's early-stage status: document every fallback path and verify actual installed compiler versions before coding.
