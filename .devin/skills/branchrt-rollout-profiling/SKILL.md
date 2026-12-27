---
name: branchrt-rollout-profiling
description: Gate-0 Nsight Systems/Compute profiling and roofline analysis workflow for latent world-model rollout and planning workloads across DGX Spark (GB10 sm_121), Calder (H200 sm_90), and Aire (L40S sm_89) before building custom kernels or runtimes.
---

# BranchRT Rollout Profiling & Gate-0 Audit

Run this workflow **before** writing any custom GPU kernel or branching runtime primitive for a world-model planner (RoboJEPA, LeWorldModel, GeoSurg contact/spatial planners, etc.).

## 1. Eliminate Host & Config Mistakes First (Never Optimize Bugs)

Before profiling compute, verify:
1. **Device residency:** Confirm zero pageable DtoH/HtoD copies (`features.cpu()`, `actions.cpu()`, numpy round-trips) inside the planning loop.
2. **Allocator & GC noise:** Check per-batch `gc.collect()`, Python loops over batch elements, and naive `torch.cat` copies of growing KV/state caches.
3. **Baseline invariance:** Pin RNG seed and verify baseline decisions (top-1 candidate, score tolerance) so speedups compare apples-to-apples.

## 2. Capture Two-Tier Traces (`nsys` -> `ncu`)

1. **System timeline (`nsys`):** Wrap one steady-state planning step (after warmup) with NVTX ranges (`encode`, `branch_copy`, `transition_fwd`, `objective_rank`, `prune_compact`, `elite_refit`).
   - Flag **launch gaps** (host-bound), **memcpy DtoH/HtoD**, **stream bubbles**, and **allocator stalls**.
   - Measure wall share of `state/branch management` vs `neural forward compute` vs `scoring/ranking`.
2. **Kernel roofline (`ncu`):** Profile only the top 3–5 kernels by exclusive GPU time.
   - Collect achieved **DRAM/unified-memory BW (GB/s)**, **SM/Tensor throughput (%)**, **occupancy**, **registers/shared memory**, and **arithmetic intensity `I` (FLOPs/byte)**.
   - Classify each hotspot using `P_attainable = min(P_peak, BW_memory * I)`.

## 3. Target-Architecture Portability Check

Never extrapolate one GPU's bottleneck to another:
- **DGX Spark (`GB10`, `sm_121`, ARM64):** Unified memory (273 GB/s nominal BW). Best for fast local dev, CUDA Rust toolchain iteration, unified-memory pressure checks, and agent API/MCP integration. Low BW makes memory-traffic bugs jump out immediately.
- **Aire (`L40S`, `sm_89`, x86-64):** Discrete PCIe Ada GPU (48 GB). Best for clean discrete-VRAM compatibility checks, `compute-sanitizer`, and non-Blackwell CI benchmarks (watch Aire's 1.5M inode cap).
- **Calder (`H200 NVL`, `sm_90`, x86-64):** High-BW HBM3e (96/141 GB class per SKU; confirm live via `nvidia-smi`). Reserve for large-scale profiling, WGMMA/TMA kernel validation, and multi-arch final benchmarks.

*(Note: verify `nvcc --version` / CUDA 13+ availability, `rustup` target, and `nsys`/`ncu` permissions on each host before scheduling runs.)*

## 4. Mandatory Gate-0 GO / NO-GO Criteria

Write a concise table before writing kernel/runtime code:
- **Kernel GO:** Standalone op accounts for >= 5% of post-fix step time (or causes OOM via materialised intermediates), is clearly bandwidth- or launch-bound on roofline, and has a clean target speedup (>= 1.5x vs `torch.compile` on at least one arch) without regressing numerical tolerance.
- **Runtime (arena/CoW) GO:** State cloning, KV `repeat`, compaction, or allocator fragmentation accounts for >= 10% of post-fix step time **or** blocks feasible candidate budget `K` / horizon `H` via VRAM OOM.
- **NO-GO:** Workload is > 85% dense GEMM / FlashAttention forward compute with no state-memory bottleneck — redirect effort to model/algorithmic compute (e.g. mixed precision, depth allocation) instead of custom rollout plumbing.

## 5. Deliverable Format

Save every Gate-0 audit with exact job IDs, host GPU/CUDA versions, NVTX breakdown table, roofline numbers, baseline invariance diff, and explicit **GO / NO-GO** verdict per candidate primitive.
