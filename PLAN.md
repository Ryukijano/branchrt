# BranchRT Execution Plan — Spark First (Without Derailing Paper Deadlines)

**Paper deadline reminder:** ICWM (2027-01-08), ICML (2027-01-22), MICCAI (2027-02-25). Keep BranchRT bounded to small, high-signal steps until submissions lock.

---

## Why Start on DGX Spark (`spark-1240-tailscale`)?

1. **Zero queue & live right now** — interactive turnaround vs. waiting behind `25/28` busy Aire nodes and `5/7` busy Calder H200 nodes.
2. **Already has CUDA 13.0 + `nsys` + `103 GiB` free unified RAM + `628 GB` free disk** — matches Hugging Face's CUDA 13+ requirement for Rust CUDA builds.
3. **273 GB/s unified memory exposes bandwidth/copy bugs immediately** — if an arena or fused kernel cuts traffic cleanly on GB10, it pays off everywhere (then validate discrete-VRAM & cache-cliff effects on Aire L40S and final Hopper HBM3e numbers on Calder H200).
4. **Watch the `sm_121` trap:** GB10 is consumer/desktop Blackwell (`sm_121`), NOT datacenter `sm_100` (no `tcgen05`, no TMEM, no WGMMA, no DSMEM/clusters; `mma.sync` only, 99 KB smem/block). Always target `sm_121a` / `sm_121f`.

---

## Phase 0 — Environment Check & Gate-0 Profile on Spark (DONE 2026-12-25)

- [x] Verified Spark `~` venvs, `~/.cargo/env` (`1.95.0` + `nightly-2026-08-28` + `cargo-oxide 0.2.1` @ `NVlabs/cuda-oxide` `55fa8034...`), CUDA `13.0.88` (`cuda_cccl 13.0.85`), `nsys`/`ncu`/`compute-sanitizer`, and `~/aimsenv` (`torch 2.11.0+cu130`). See [TOOLCHAIN_PINS_SPARK.md](crates/branchrt-kernels/TOOLCHAIN_PINS_SPARK.md).
- [x] Measured real GB10 roofline (`79.69 s`, zero OOM, `103.06 -> 101.95 GiB` free) — DRAM triad **`231.9 GB/s`** (`84.9%` of 273 nominal), L2 copy **`738.4 GB/s`**, FP32 **`19.14 TFLOPS`** (ridge `82.6`), TF32 **`43.91 TFLOPS`** (ridge `189.4`), BF16 **`98.02 TFLOPS`** (ridge `422.7`), FP16 **`95.57 TFLOPS`** (ridge `412.2`). Full report: [GATE0_GB10_SUMMARY.md](bench/GATE0_GB10_SUMMARY.md).
- [x] Measured KV-cache microbench (`rj1b_L40_B64_full`, `23.52 GiB`): `roll_index` **`263.8 ms (+23.59 GiB)`**, `torch.cat` **`231.8 ms (+23.59 GiB)`**, vs single-slot **`31.18–31.29 ms (0.000 GiB)`** (**`8.43–8.46x`**); `compute_new_pose` CPU `scipy` vs GPU SO(3) at `B=512`: **`21.645 -> 0.323 ms` (`67.1x`)**.
- [x] Gate-0 verdicts locked:
  - **Do first (pure Python, zero custom kernels):** `T0_KEEP_GPU=1` + cached 3D RoPE `cos`/`sin` + GPU `compute_new_pose()` + in-place ring buffer.
  - **K1 `branch_kv_gather_scatter`:** **CONDITIONAL GO** — NO-GO as `identity`-only single-slot append (PyTorch `index_copy_` already hits `87–99.5%` of DRAM ceiling); **GO** for **zero-copy shared-prefix `ctx=2` indirection + optional `quant_i8_sym` + single-launch multi-layer fusion**.
  - **K2 `traj_risk_reduce` & K3 `segmented_topk_select`:** **DEFER** until post-fix `nsys` traces (note Spark's `cuda_cccl 13.0.85` lacks `cub::DeviceSegmentedTopK`).
  - **Dense GEMM / FlashAttn / residual RoPE:** **NO-GO / HOLD**.

## Phase 1 — Scaffold `branchrt` Workspace & First Standalone Kernel (v0.1, In Progress)

- [x] Created minimal zero-dep Cargo workspace (`Cargo.toml`, `rust-toolchain.toml` `1.95.0`, `crates/branchrt-core/`): **7/7 tests pass**, **0 clippy warnings** on Windows (`+stable-x86_64-pc-windows-gnullvm`).
- [x] Wrote `crates/branchrt-kernels/` contract (`SPEC_KV_GATHER_SCATTER.md`) and `reference/kv_gather_scatter_ref.py`: **37/37 pytest pass**.
- [ ] Run `cargo test --workspace --offline` directly on DGX Spark to verify the pinned `rustc 1.95.0` toolchain.
- [ ] Implement the pure-Python baseline wins (`compute_new_pose` GPU SO(3), cached RoPE `cos`/`sin`, in-place ring buffer) and capture post-fix `nsys` trace (note `flash_attn` is absent in `~/aimsenv`).
- [ ] Implement **K1 (`branch_kv_gather_scatter`)** in `cuda-oxide` `0.2.1` (pinned `nightly-2026-08-28`, `/usr/local/cuda-13.0/bin/...`, `.target sm_121a`) with CUDA C++ `.cu` fallback, passing the 7-point publication gate (incl. `compute-sanitizer`).
- [ ] Defer `hf-kernel-builder` / `nix` / `tvm-ffi` packaging setup (not currently installed on Spark) until K1 passes Spark verification.

## Phase 2 — Cross-Architecture Validation (Aire L40S → Calder H200)

- [ ] **Aire (`sm_89`):** Run `compute-sanitizer` + discrete-VRAM & 96 MB L2 cache-cliff check (mind Aire's 80% inode cap — clean build target dirs).
- [ ] **Calder (`sm_90`):** Run H200 NVL `nsys`/`ncu` roofline + 1B RoboJEPA ring-buffer memory fit test (`B=64` & `B=128`).
- [ ] Package winning standalone kernels via `hf-kernel-builder` (`tvm-ffi`/DLPack) under `Ryukijano/*`.

## Phase 3 — Runtime & Agent API (v0.2 → v0.3, strictly gated on Phase 0–2)

- [ ] Add `branchrt-arena` (5-bucket `MemoryLedger`, immutable prefix slabs, ring buffers) + `branchrt-sched` (chunk planner).
- [ ] Expose `branchrt-py` (PyO3/Maturin, zero-copy DLPack) and `branchrt-mcp` (typed MCP/CLI/gRPC with budget admission & cancellation).
