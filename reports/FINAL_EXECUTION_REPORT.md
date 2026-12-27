# BranchRT execution report — 2026-12-26

## Executive status

**DONE_WITH_CONCERNS.** The implementable DGX Spark scope is complete and verified remotely. Cross-architecture execution, HF publication, cutile compilation, real RoboJEPA checkpoint rollout, and real GeoSurg parity remain externally blocked; none of those blocked items are claimed as results.

## Green evidence on DGX Spark

### K1 `kv_gather_scatter`

- CUDA C++ fallback: 38/38 parity; memcheck/racecheck/initcheck/synccheck all zero-error.
- GB10 benchmark highlights: quanti8 11.66–12.18x; vectorized dequant 6.12–6.22x; identity near memory bandwidth.
- Rust cuda-oxide crate now has lib/bin split, pointer-table identity, vectorized dequant, small-group quant, validators, strict-finite error propagation, and host-side deterministic backward.
- Rust remote evidence: build clean, selftest PASS, all four sanitizers zero errors, identity vec16 189.9 GB/s, dequant vec16 170.8 GB/s.
- Evidence: `reports/k1/STATUS.md`, `reports/K1_V011_GB10.md`.

### Fused axial RoPE + KV append

- CUDA C++ fallback: 7/7 parity on Spark; all four sanitizers clean.
- GB10 benchmark: 13.255 ms / 208.4 GB/s in the original run; rerun measured 15.414 ms / 179.2 GB/s with identical code path, so clock variance is documented rather than hidden.
- cuda-oxide track: builds and selftest passes 8/8, including fp32 bitwise exactness and fp16/bf16 bit parity vs host RNE emulation.
- HF packaging scaffold exists (`build.toml`, `flake.nix`, `CARD.md`, tests, benchmark), unevaluated because Nix/kernel-builder/auth are absent.
- Evidence: `reports/rope/STATUS.md`, `reports/ROPE_KV_GB10.md`.

### K2 `traj_risk_reduce` Mode A

- CUDA C++ fallback: 11/11 parity across l1/l2/cosine and fp32/fp16/bf16, including masked/valid NaN semantics.
- GB10 benchmark: 156.52 ms vs eager 1564.04 ms at B=1024,T=5,V=2,P=300,D=1664 fp16, 9.99x speedup, 65.3 GB/s.
- memcheck/racecheck/initcheck/synccheck all clean; raw logs in `reports/k2/logs/`.
- cutile-rs scaffold is present but intentionally not compiled because tileiras requires CUDA >=13.2 while Spark has CUDA 13.0.88.
- Evidence: `reports/k2/STATUS.md`, `reports/k2/status.json`.

### Unified Rust runtime workspace

Root workspace now includes `branchrt-core`, `branchrt-arena`, `branchrt-sched`, `branchrt-mcp`, and `branchrt-py`; kernel crates remain deliberately outside the workspace.

Final remote verification on Spark:

- `cargo fmt --all -- --check`: PASS
- `cargo test --workspace --offline`: PASS, 63 tests total (core 7, arena 10, sched 28, mcp 10, py Rust contract 8)
- `cargo clippy --workspace --all-targets --offline -- -D warnings`: PASS
- `cargo check -p branchrt-py --features python --offline`: PASS
- Evidence: `reports/workspace_final_checks_spark.log`, `reports/workspace_clippy_spark.log`, `reports/workspace_test_spark.log`, `Cargo.lock`.

### v0.2 crates

- `branchrt-arena`: generational handles, immutable prefix slabs, CoW block tables, ring buffers, bounded pinned staging, event-ordered reclamation, DLPack descriptor validation, mock CPU backend; 10/10 tests.
- `branchrt-sched`: budget admission, chunk planner/executor, index-keyed deterministic RNG, cancellation, FP32 ranking/tie-break, trace export; 28/28 tests.
- Evidence: `reports/arena/STATUS.md`, `reports/sched/STATUS.md`.

### v0.3 control plane and Python bindings

- `branchrt-mcp`: typed schema for all 10 tools, proto schema-of-record, structured errors, transport seams, path traversal rejection, deterministic serde tests; 10/10 tests.
- `branchrt-py`: PyO3 optional feature, Maturin scaffold, GIL-safe layering, structured Python errors, mock engine create/fork/execute/cancel, DLPack validation; 8/8 Rust tests and 6/6 pytest tests were verified by the worker before workspace integration.
- Evidence: `reports/mcp/STATUS.md`, `reports/py/STATUS.md`.

### External adapters and staging

- RoboJEPA shim math parity remains green; checkpoint-agnostic runner interface exists without mutating the research repo.
- LeWM guard accepts a real PushT config and refuses the contaminated DROID config (`input_dim=35`).
- GeoSurg PrefixReplayFallback is deterministic and synthetic-only.
- Calder/Aire/Isambard Slurm scripts are staged with 1 node, 1 GPU, 30 minute defaults.
- Evidence: `reports/adapters/STATUS.md`.

## Backups and reproducibility

- Windows initial backup: `D:\Backups\branchrt-pre-exec-20261226T093257Z.zip`, SHA256 `1fa2ed12fa062f1cec19d4255bc251eb779de336816128215d5e6d96a0cb2843`.
- Spark initial backup: `/home/aimsgroupuol/backups/branchrt-pre-exec-20261226T093306Z.tar.gz`, SHA256 `cff51f10b8ce963249f0945669abc5ce42dd797e5436882052c3ec1939430dc6`.
- Final Windows backup metadata: see `reports/backup_latest.json` (written after the archive to avoid circular hashes).
- Final Spark backup: `/home/aimsgroupuol/backups/branchrt-exec-final.tar.gz`, 102 MiB, SHA256 `2e814d1afd7226bdd23a8d8c77e7e6ceef23b2e1abc5153a0e22728a001789b7`.
- Reproducibility manifest: `reports/reproducibility_manifest.json` and `reports/SHA256SUMS.txt` (894 logical files).

## External blockers not claimed as complete

1. Calder/Aire: both multiplexed SSH channels still DOWN after opening the human login window; password+Duo must be completed outside chat.
2. Isambard: Clifton SSH timed out during banner exchange; human refresh required.
3. HF Kernel Hub: no HF login, no Nix, no kernel-builder; therefore no builds or publications were performed.
4. K2 cutile: blocked on tileiras/CUDA >=13.2 or provisioned kernel-builder environment.
5. Real RoboJEPA 22M invariance: runner and Slurm job staged, but real checkpoint execution requires Isambard access and repo-specific `load_wm` hook binding.
6. GeoSurg: no runnable workload artifact exists; only synthetic PrefixReplayFallback is verified.
7. Networked MCP/CLI/gRPC servers are not implemented; this delivery contains the typed schema, service trait, proto schema-of-record, transport seams, and mock backend.

## Organization

- Report index: `reports/README.md`
- Stage ledger: `reports/MASTER_EXECUTION_STATUS.md`
- Final report: `reports/FINAL_EXECUTION_REPORT.md`
- Spark canonical mirror: `~/projects/branchrt`
- Slurm staging: `integrations/cluster/`, `integrations/isambard/`
- Raw kernel logs: package-local `reports/logs/` plus copied report directories


## Cross-architecture update — Perch access

Perch showed Calder/Aire connected through WSL. Aire L40S job `10222840` completed green: K1 38/38 parity, RoPE 7/7, K2 11/11, and memcheck zero errors for all three compact suites. See `reports/crossarch/CROSSARCH_STATUS.md`. Calder H200 job `1376449` is submitted but still pending for scheduler priority; no H200 result is claimed. Isambard is closed until 5 January 2027.

## torch.compile pre-share comparison

Aire job `10234184` validated the optimized contiguous group-size-128 K1 quant path with 38/38 K1 parity. Steady-state torch.compile comparisons are now: K1 quant 1.040–1.044x faster at tested contiguous shapes and 0.998x parity for the separate-layer compiled loop; K1 dequant 1.026–1.058x faster; K2 1.797x faster. Eager-only 6–16x speedups must not be the public headline. See `BRANCHRT_WRITEUP.md` section 4.4 and `reports/crossarch/CROSSARCH_STATUS.md`.

K1 post-optimization sanitizer sweep: Aire job `10234204` ran memcheck, racecheck, initcheck, and synccheck against the compact 27-check suite including the group-size-128 fast path. Results: 27/27 parity checks passed in each run; memcheck/initcheck/synccheck reported 0 errors; racecheck reported 0 hazards, 0 errors, and 0 warnings. Logs: `reports/crossarch/aire-l40s-full-sanitizers/`.
