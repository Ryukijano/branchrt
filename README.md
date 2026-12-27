# BranchRT — GPU-Native World Model Execution Engine & Standalone Kernels

**Local context hub:** `D:\Projects\branchrt\`  
**Created:** 2026-12-25 (`Europe/London`)  
**Status:** Design & Gate-0 complete on existing data; **zero GPU code written yet**, zero jobs launched.

> **Core rule:** Every kernel and runtime crate must cite a verified Gate-0 bottleneck after eliminating trivial host/Python mistakes (like `features.cpu()` DtoH, uncached RoPE `cos`/`sin` tables, and CPU `scipy.Rotation` pose updates).

---

## Documents in This Folder

- [gate0_bottleneck_spec.md](docs/gate0_bottleneck_spec.md) — Forensic reconciliation of RoboJEPA 22M/1B traces (`t0_speed`, `t0_memory`), true post-`keep_gpu` bottlenecks, GB10/L40S/GH200/H200 roofline matrix, and exact `nsys`/`ncu` Gate-0 plan.
- [v01_kernel_shortlist.md](docs/v01_kernel_shortlist.md) — Ecosystem audit (Warp, cuRobo, MCTX, CCCL 3.3.0, `cutile-rs`, `cuda-oxide`, `kernels-community-rs`), top 3 standalone v0.1 HF kernels (`branch_kv_gather_scatter`, `traj_risk_reduce`, `segmented_topk_select`), and 7-point publication gate.
- [architecture_blueprint.md](docs/architecture_blueprint.md) — 6-crate acyclic Cargo workspace (`core`, `kernels`, `arena`, `sched`, `py`, `mcp`), H1–H3 zero-silent-copy & M1–M4 memory-ledger invariants, adapter traits (RoboJEPA / LeWM PushT / GeoSurg-WAM), and v0.1 → v1.0 phase gates.
- [PLAN.md](PLAN.md) — Hardware order (**DGX Spark GB10 first** → Aire L40S → Calder H200) and concrete next actions.

---

## Verified Hardware Availability (2026-12-25 ~23:06 UTC)

| Host | Arch / GPU | Live Status | Key Specs / Toolchain | Role in BranchRT |
|---|---|---|---|---|
| **DGX Spark (`spark-1240-tailscale`)** | `aarch64` / **NVIDIA GB10 (`sm_121`)** | **LIVE, zero queue** | Driver `580.173.02`, **CUDA `13.0.88`** (`nvcc`/`ptxas`/`nsys`/`ncu`/`compute-sanitizer`), **`rustc`/`cargo 1.95.0` + `cargo-oxide`** (incl. `nightly-2026-08-28` + existing `~/projects/cuda-oxide-demo`), **`~/aimsenv`: `torch 2.11.0+cu130` (`(12, 1)`)**, `103 GiB` / `121 GiB` RAM free, `628 GB` disk free | **Start here:** fast interactive dev, `cutile-rs`/`cuda-oxide` bring-up, `nsys` traces, unified-memory & agent MCP testing |
| **Aire (`aire-rash`)** | `x86-64` / **L40S (`sm_89`)** | `25/28` busy, `0` idle, `3` offline | 48 GB GDDR6 ECC, 864 GB/s BW, 96 MB L2 (`455G/1T`, **80% inodes**) | **Step 2:** discrete-VRAM portability, `compute-sanitizer`, non-Blackwell benchmarks |
| **Calder (`calder-rash`)** | `x86-64` / **H200 NVL (`sm_90`)** | `5/7` busy, `0` idle, `2` offline | 141 GB HBM3e, 4.8 TB/s BW (`1.8 TB` used) | **Step 3:** large-scale HBM3e profiling, WGMMA/TMA comparisons, final multi-arch benchmark table |
| **Local PC (`RyukijanoZ`)** | Windows x86-64 | Local | `rustc`, `cargo`, **CUDA 13.4** (`nvcc`), Python `3.13` | Context hub, docs, pure-Rust unit tests (`branchrt-core`) |

*(Note: on `spark-1240-tailscale`, source `~/.cargo/env` for Rust/Cargo/`cargo-oxide` and use `~/aimsenv/bin/python` for PyTorch. `perf_event_paranoid=4`, so `ncu` hardware counters may need permissions; `nsys`, `compute-sanitizer`, and CUDA events work without changes.)*

---

## Key Verified Findings from Existing Data (Why BranchRT Exists)

1. **Host DtoH was 75.2%, now eliminated:** `features.cpu()` was `86.5–87.3 s` in RoboJEPA 22M (`227.3 → 69.4 s`, **3.2–3.3×** with `T0_KEEP_GPU=1` + `T0_CHUNK=512`).
2. **Surprise correction to `t0_speed/README.md`:** Non-double-counted leaf kernel times show **FlashAttn + GEMM = only 22.2%** (`6.54 / 29.51 s`) of post-DtoH CUDA time at `B=128` — **~69% (`20.44 s`)** is unfused `elementwise_kernel*` (uncached RoPE `arange`/`pow`/`einsum`/`sin`/`cos`/`stack` every layer & step!) + `CatArrayBatchedCopy` + `vectorized_gather_kernel` KV rolling shift.
3. **True memory/cloning wall on 1B:** `kv = 0.367 GiB/cand`; naive `roll_index` allocates a **`+1× KV` transient** (`+23.5 GiB` at `B=64`, OOM at `B=128`). Eliminating full ring-roll copies cuts theoretical KV DRAM traffic **8×**.
4. **Still-unfixed host sync:** `compute_new_pose()` uses `.cpu().numpy()` + `scipy.spatial.transform.Rotation` per step (`@torch.compiler.disable`), breaking CUDA Graphs and `torch.compile`.

---

## Turnstone Team & Skills

- **Family `BranchRT`:**
  - `BranchRT Profiler & Gatekeeper` — Gate-0 `nsys`/`ncu` profiling & roofline verdicts
  - `BranchRT Kernels (CUDA Rust & HF)` — standalone `cutile-rs` / `cuda-oxide` + fallback kernels
  - `BranchRT Runtime & Agent API` — 6-crate Rust workspace, arena, scheduler, MCP/CLI/gRPC
- **Shared existing Agents (do not duplicate):** `Systems & Compute` (Python repos), `Cluster Hygiene (Calder & Aire)` (Slurm/quotas)
- **Custom skills saved:** `cuda-rust-hf-kernels`, `branchrt-rollout-profiling` *(planned next: `branchrt-agent-mcp`)*
- **Key existing skills reused:** `cuda-profiling`, `nsight-profiling-gpu`, `compute-sanitizer-diagnose-cuda-bugs`, `dgx-monitor`, `blackwell-sm121-targeting-gb10`, `blackwell-fp4-fp8-block-scaling-ptx-gb10`, `cuda-tile-advanced-gb10`, `hopper-flashattention-3`, `ada-l40s-optimization`, `tilegym-*`, `warp-eval`, `huggingface-hub`
