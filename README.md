# BranchRT — GPU-Native Branching Execution for World-Model Rollouts

BranchRT is a Rust execution engine plus a set of standalone CUDA kernels for **branched latent world-model rollouts**: the workload where a robot (or agent) evaluates many candidate action sequences in parallel, and the model's KV/state caches must be copied, branched, quantized, gathered, and reduced without round-tripping through Python or host memory.

**Status: v0.3 — validated on three GPU architectures.** Correctness, memory-safety, and steady-state bandwidth evidence below is reproduced from archived JSON/logs in `reports/`.

## Evidence summary (2026-12-26)

All numbers are steady-state medians. Correctness gates: randomized + edge-case parity vs. a PyTorch reference, `compute-sanitizer` memcheck/racecheck/initcheck/synccheck. Performance baseline: **`torch.compile`**, not just eager PyTorch.

### Kernel correctness & memory safety

| Kernel | Parity | Sanitizers | Architectures validated |
|---|---|---|---|
| K1 `kv_slot_gather_scatter` | **38/38** | **0 errors / 0 hazards**, all 4 tools | GB10 `sm_121`, L40S `sm_89`, H200 `sm_90` |
| `fused_axial_rope_kv_append` | **7/7** | 0 errors | GB10, L40S, H200 |
| K2 `traj_risk_reduce` | **11/11** | 0 errors | GB10, L40S, H200 |

### Performance vs. `torch.compile` (Aire L40S, job 10234184)

| Workload | `torch.compile` | BranchRT CUDA | Result |
|---|---:|---:|---|
| K1 contiguous quant (1B/22M shapes) | 672–682 GB/s | **702–710 GB/s** | **1.04× faster** |
| K1 dequant | 651–654 GB/s | **670–689 GB/s** | **1.03–1.06× faster** |
| K1 separate-layer pointer-table quant | 707.8 GB/s | 706.5 GB/s | **0.998× — parity** |
| K2 trajectory-risk reduction | 6.81 ms | **3.79 ms, 674 GB/s** | **1.80× faster** |

The ~670–710 GB/s figures are roughly 75–80% of the L40S's nominal 864 GB/s — i.e. these kernels are memory-roofline-bound, which is the meaningful evidence (not the larger speedups vs. eager PyTorch, which is a weak baseline).

### H200 scaling (Calder, job 1387192 — pre-optimization kernel revision)

| Kernel | H200 result |
|---|---|
| K1 identity pointer-table, single launch, 40 layers | **2,190 GB/s** (1.9× vs. per-layer slice copy) |
| K1 identity 6D gather | **2,538 GB/s** (2.2× vs. `torch.index_copy`) |
| K1 dequant | **2,550–2,580 GB/s** |

A re-run with the optimized quant path and `torch.compile` baselines is queued as Calder job `1427560`; H200 quant numbers will be updated when it lands.

### Scope honesty

- The compile-level **quant** claim applies to the optimized contiguous `group_size=128` fast path; other group sizes/layouts use the general fallback and are not yet claimed compile-competitive.
- Rust `cuda-oxide` kernel ports compile and pass sanitizers but are not yet at CUDA C++ performance parity; `cutile-rs` is scaffolded, blocked on CUDA/tileiras ≥ 13.2.
- Hugging Face Kernel Hub packaging (`build.toml`, tvm-ffi) is staged, not published.

## Repository layout

| Path | Contents |
|---|---|
| `crates/branchrt-core` | Contract types, memory ledger, error taxonomy — 7/7 tests |
| `crates/branchrt-arena` | Immutable prefix slabs, copy-on-write block tables, ring buffers, generation-checked handles — 10/10 tests |
| `crates/branchrt-sched` | Memory-budget admission, chunk planning, deterministic RNG/scoring, cancellation, trace export — 28/28 tests |
| `crates/branchrt-mcp` | Typed schema for 10 control-plane tools, proto schema-of-record, MCP/CLI/gRPC seams — 10/10 tests |
| `crates/branchrt-py` | PyO3 bindings scaffold — 8/8 Rust contract tests |
| `crates/branchrt-kernels` | K1 CUDA/cuda-oxide kernels, references, verification harnesses |
| `crates/branchrt-kernels/axial-rope-kv-rs` | Fused axial RoPE + KV append kernel |
| `crates/branchrt-kernels/traj-risk-rs` | K2 trajectory-risk reduction kernel + cutile-rs scaffold |
| `integrations/` | RoboJEPA / LeWM PushT / GeoSurg adapter contracts, Slurm validation scripts |
| `bench/` | Gate-0 Nsight Systems profiling evidence for the RoboJEPA-22M rollout |
| `reports/` | Archived benchmark JSON, sanitizer logs, cross-architecture evidence |
| `BRANCHRT_WRITEUP.md` | Full engineering narrative write-up |

Workspace: **63 tests passing**, `clippy -D warnings` clean, `cargo fmt --check` clean (verified on DGX Spark, rustc 1.95).

## Why this exists

Gate-0 Nsight profiling of a RoboJEPA-22M branching rollout on DGX Spark (GB10) showed that after fixing pure-Python mistakes (2.33–2.38× step-time reduction), the dominant remaining cost was cache motion: KV gather/scatter, RoPE+KV append, and trajectory scoring — exactly the operations that eager PyTorch executes as many small, unfused, allocation-heavy kernels. BranchRT moves them into single-launch, validated, memory-roofline-bound kernels with a Rust control plane that enforces zero-silent-copy and memory-ledger invariants.

## Reproduce

Cluster validation scripts are in `integrations/cluster/` (`cuda_validate.sh` + per-cluster Slurm scripts). Each kernel crate has a `verify_*.py` harness (`--bench --out-json`) and a pure-Python reference implementation; see `reports/README.md` for the evidence index.

## License / status

Research-grade pre-1.0 software. Kernel specs in `crates/branchrt-kernels/SPEC_KV_GATHER_SCATTER.md`; architecture blueprint in `docs/architecture_blueprint.md`.
