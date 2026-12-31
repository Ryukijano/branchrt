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
- [x] Run `cargo test --workspace --offline` directly on DGX Spark. **Done:** Linux/Spark workspace verification is recorded in `reports/MASTER_EXECUTION_STATUS.md` (126/126 passing at the verified revision); Windows host verification remains environment-blocked rather than a source regression.
- [x] Implement the pure-Python baseline wins (`compute_new_pose` GPU SO(3), cached RoPE `cos`/`sin`, in-place ring buffer). **Done/closed:** the shims live under `integrations/robojepa/` with parity evidence; a standalone post-fix `nsys` artifact is retired as redundant after direct kernel benchmarks plus real-checkpoint native E2E evidence.
- [x] Implement **K1 (`branch_kv_gather_scatter`)** in `cuda-oxide` with CUDA C++ `.cu` fallback. **Done with concerns:** the `.cu` fallback is the artifact of record (38/38 parity, sanitizer and cross-arch evidence); the cuda-oxide track has selftest/sanitizer evidence but remains a development track, not a torch-callable replacement.
- [x] Close `hf-kernel-builder` / `nix` / `tvm-ffi` packaging setup. **Closed as externally blocked/held:** scaffolds and CI `upload=false` evidence exist; Spark lacks Nix/tvm-ffi and public publication requires explicit human approval.

## Phase 2 — Cross-Architecture Validation (Aire L40S → Calder H200)

- [x] **Aire (`sm_89`):** Run `compute-sanitizer` + discrete-VRAM validation. **Done:** post-vectorization L40S parity/sanitizer evidence is recorded in `reports/MASTER_EXECUTION_STATUS.md` (`10299166`, `10299393`); inode-cap cleanup remains an operational requirement, not a missing kernel gate.
- [ ] **Calder (`sm_90`):** H200 full validation is **externally blocked**: older job `1427560` gave partial coverage and newer job `1547985` requires fresh Duo/login access for collection/rerun. Do not claim complete H200 parity/performance until those results are pulled.
- [ ] Package/publish winning standalone kernels under `Ryukijano/*` — **held for explicit publication approval and externally blocked toolchain pieces**; local packaging scaffolds plus `upload=false` CI evidence exist, but no HF mutation is authorized.

## Phase 3 — Runtime & Agent API (v0.2 → v0.3, strictly gated on Phase 0–2)

- [x] Add `branchrt-arena` (5-bucket `MemoryLedger`, immutable prefix slabs, ring buffers) + `branchrt-sched` (chunk planner). **Done:** workspace implementation and remediation evidence are recorded in the master execution status.
- [x] Expose `branchrt-py` (PyO3/Maturin, zero-copy DLPack) and `branchrt-mcp` typed control plane. **Done/closed:** Python wheel/DLPack evidence exists; MCP stdio JSON-RPC and CLI executable are implemented and verified. Networked gRPC remains a proto/schema integration contract and is retired/blocked for this package cycle rather than silently missing.
