# BranchRT — GPU-Native Branching Execution for World-Model Rollouts

BranchRT is a Rust execution engine plus a set of standalone CUDA kernels for **branched latent world-model rollouts**: the workload where a robot (or agent) evaluates many candidate action sequences in parallel, and the model's KV/state caches must be copied, branched, quantized, gathered, and reduced without round-tripping through Python or host memory.

**Status: v0.3 — correctness evidence on three GPU architectures; performance claims are scoped by architecture and benchmark validity.** Correctness, memory-safety, and steady-state bandwidth evidence below is reproduced from archived JSON/logs in `reports/`; invalid or incomplete baselines are explicitly marked rather than promoted.

## Evidence summary (corrected 2026-12-29)

All performance numbers are steady-state medians. Correctness gates use randomized + edge-case parity vs. a PyTorch reference. Sanitizer coverage is **not uniform across kernels or GPUs**, so the matrix below states the exact kernel/architecture/tool coverage. `torch.compile` comparisons are claimed only where the baseline itself is valid.

### Kernel correctness & memory safety

| Kernel | Architecture | Parity | Sanitizer evidence actually run |
|---|---|---|---|
| K1 `kv_slot_gather_scatter` CUDA C++ | GB10 `sm_121` | **38/38** | memcheck/racecheck/initcheck/synccheck: 0 errors; racecheck 0 hazards |
| K1 `kv_slot_gather_scatter` CUDA C++ | L40S `sm_89` | **38/38** | original compact memcheck 24/24: 0 errors; post-optimization compact 27/27 under all 4 tools: 0 errors / 0 hazards |
| K1 `kv_slot_gather_scatter` CUDA C++ | H200 `sm_90` | **38/38** | memcheck only, compact 27/27: 0 errors; racecheck/initcheck/synccheck **not run** |
| `fused_axial_rope_kv_append` CUDA C++ | GB10 | **7/7** | all 4 tools on compact 3/3 sanitizer suite: 0 errors / 0 hazards |
| `fused_axial_rope_kv_append` CUDA C++ | L40S | **7/7** | job `10267615` compact 3/3 under all 4 tools: 0 errors / 0 hazards |
| `fused_axial_rope_kv_append` CUDA C++ | H200 | **7/7** | memcheck only, compact 3/3: 0 errors |
| K2 `traj_risk_reduce` CUDA C++ | GB10 | **11/11** | all 4 tools on compact 6/6 sanitizer suite: 0 errors / 0 hazards |
| K2 `traj_risk_reduce` CUDA C++ | L40S | **11/11** | job `10267615` compact 6/6 under all 4 tools: 0 errors / 0 hazards |
| K2 `traj_risk_reduce` CUDA C++ | H200 | **11/11** | memcheck only, compact 6/6: 0 errors |

The GB10 axial-RoPE sanitizer logs predate a no-op `[[maybe_unused]]` warning cleanup; the kernel body was unchanged. The K1 Rust `cuda-oxide` track has all-four-tool GB10 sanitizer evidence only for its selftest subset, not the full CUDA C++ 38-check parity suite.

### Performance vs. `torch.compile` (DGX Spark GB10 / Aire L40S)

| Workload | `torch.compile` | BranchRT CUDA | Result |
|---|---:|---:|---|
| K1 contiguous quant (1B/22M shapes, GB10 `f293f92`) | 2.528–3.068 ms | **2.474–2.974 ms** (`241.25–241.74 GB/s`) | **1.02–1.03× faster** vs `torch.compile` |
| K1 contiguous quant (`22M_24L_B32`, L40S `v2` job `10299166`, `vec16`) | 1.060 ms (`676.8 GB/s`) | **1.014 ms (`707.8 GB/s`)** | **1.045× faster** (`16.60×` vs eager) |
| K1 contiguous quant (`1B_40L_B16`, L40S `v2` job `10299166`, `vec16`) | 0.888 ms (`673.6 GB/s`) | **0.878 ms (`681.1 GB/s`)** | **1.011× faster** (`16.13×` vs eager) |
| K1 dequant (`1B_40L_B16`, L40S `v2` job `10299166`) | 0.918 ms (`651.4 GB/s`) | **0.867 ms (`689.4 GB/s`)** | **1.059× faster** (`6.59×` vs eager) |
| K1 separate-layer pointer-table quant (L40S `v2` job `10299166`) | 1.694 ms (`706.1 GB/s`) | 1.709 ms (`699.7 GB/s`) | **0.991× — parity** |
| K2 trajectory-risk reduction (GB10 `f293f92`, fair `fp16` input) | **10.109 ms** | `10.125 ms` (`252.42 GB/s`; `14.86×` eager) | **0.998× — parity** vs `torch.compile` |
| K2 trajectory-risk reduction (L40S `v2` job `10299166`, fair `fp16` input) | **3.433 ms** | **3.498 ms** (`730.7 GB/s`; `14.37×` eager) | **0.982× — near parity** (up from `0.899×`) |

Job `10299166` (`aire-l40s-v2`, `sm_89`, `0` spills, **12/12 `compute-sanitizer` runs green**) verified the vectorized K2 (`3.820 ms → 3.498 ms`, +9.2%) and `uint4`+`FastDiv32` K1 `vec16` kernels on L40S. The earlier archived K2 `1.80×` claim remains retired. For axial RoPE, the subsequent fused Q+K `Vec2` kernel (`axial_rope_kv.cu`) cut hot `fp16` register pressure from `48 → 24` regs (`0` spills across all 60 kernels, **11/11** local parity, **`241.84 GB/s` med / `245.00 GB/s` p25** = `94.5%–95.7%` of RTX 4060 `256 GB/s` peak, plus **7/7** parity & **4/4** sanitizers on Spark GB10); Aire L40S re-run awaits fresh Duo login. Raw L40S artifacts: `reports/crossarch/aire-l40s-v2/`.

**Real-checkpoint E2E (DGX Spark GB10, `28bd14d`):** Both `jepa-wm-droid` (`bf16`, 8 branches, horizon 3) and `cosmos3-edge-policy-droid` (`bf16`, 4 branches, horizon 2, `diffusers 0.44.0` overlay) passed end-to-end through Rust `WorldEngine(..., backend="native")` (`zero_leak=True`, `host_copy_bytes=0`, `host_sync_ops=0`, `top1_match=True`; see `reports/stage1b/gb10_jepa_world_engine_native.json` and `reports/stage1c/gb10_cosmos3_world_engine_native.json`). CUDA DLPack capsule suite `test_dlpack_capsule.py` passed **`9/9`** on GB10 including `test_torch_cuda_capsule_if_available`.

On L40S only, the valid K1 ~670–710 GB/s figures are roughly 75–80% of nominal 864 GB/s — evidence of memory-bandwidth efficiency on that GPU. This is more meaningful than large speedups vs. eager PyTorch, which is a weak baseline, and it must not be generalized to H200 where utilization is much lower.

### H200 results (Calder job 1427560 — completed 2026-12-28; v2 job 1547985 queued 2026-12-29)

Calder job `1427560` completed on 2026-12-28 (`torch 2.8.0+cu126`, Python 3.9, CUDA 13.3 toolkit). K1 parity remained **38/38**, axial RoPE/KV **7/7**, and K2 **11/11**. All five K1 `torch.compile` baselines in this job failed to build because the Calder Python environment lacks `Python.h`; the harness recorded those errors in JSON instead of failing nonzero. No H200 compile comparison is claimed. K2 had no `torch.compile` baseline on H200.

| Kernel/workload | H200 result | Interpretation |
|---|---:|---|
| K1 optimized contiguous quant (1B/22M shapes) | **681–684 GB/s** | ~14% of 4.8 TB/s; improved ~1.77× vs. the pre-optimization revision, but **not** memory-roofline-bound on H200 |
| K1 pointer-table quant, single launch | **665 GB/s** | ~14% of peak; improved ~1.66× vs. the pre-optimization revision |
| K1 identity pointer-table, single launch, 40 layers | **2,187 GB/s** | 45.6% of peak; **1.91× vs. `py_loop_index_copy`** and **1.56× vs. `py_loop_slice_copy`** |
| K1 identity 6D gather | **2,536 GB/s** | 52.8% of peak; 2.18× vs. `torch.index_copy` |
| K1 dequant | **2,531–2,572 GB/s** | 52.7–53.6% of peak |
| axial RoPE/KV append | **701 GB/s** | 14.6% of peak; timed harness still constructs five device pointer tables inside the measured region |
| K2 trajectory-risk reduction | **1,007 GB/s** | 21.0% of peak; no valid `torch.compile` comparison and the eager comparison is byte-mismatched |

The earlier pre-optimization job `1387192` is retained in `reports/crossarch/calder-h200/` as raw history. The H200 quant optimization itself is real, but absolute H200 utilization is low enough that these results indicate optimization headroom rather than memory-roofline saturation.

### Scope honesty

- The compile-level **quant** claim applies to the optimized contiguous `group_size=128` fast path on Aire L40S; other group sizes/layouts use the general fallback and are not yet claimed compile-competitive.
- The archived K2 `1.80×` result vs. `torch.compile` is retired; fair `fp16` re-benchmarking (`10267615`) measured **`0.899×`** (`torch.compile` `3.434 ms` vs BranchRT `3.820 ms`).
- Sanitizer evidence is per-kernel/per-architecture/per-tool as tabulated above; it is not a blanket all-tools result on all GPUs.
- Calder H200 used `torch 2.8.0+cu126` / Python 3.9, whereas Aire L40S used `torch 2.11.0+cu126` and GB10 used `torch 2.11.0+cu130`; cross-architecture software stacks are not matched.
- The axial RoPE/KV benchmark currently includes host-to-device construction of five pointer-table tensors in the timed region, so its cross-GPU scaling is a harness/kernel optimization target rather than a clean roofline measurement.
- Independent audit `reports/verification/AUDIT_2026-12-28.md` findings F1–F3, F5, F10a–e, and F11 are remediated on `main` (see the Remediation Status Addendum in that file). Kernel microbenchmark parity alone does not replace end-to-end GPU checkpoint validation on discrete HBM targets.
- Rust `cuda-oxide` kernel ports compile and have scoped selftest/sanitizer evidence, but are not yet at CUDA C++ performance parity; `cutile-rs` is scaffolded, blocked on CUDA/tileiras ≥ 13.2.
- Hugging Face Kernel Hub packaging (`build.toml`, tvm-ffi) is staged, not published.

## Repository layout

| Path | Contents |
|---|---|
| `crates/branchrt-core` | Contract types, `StateSchema` IR, memory ledger, error taxonomy — 14/14 tests |
| `crates/branchrt-arena` | Immutable prefix slabs, CoW block tables, ring buffers, async event-gated staging, DLPack 1.x descriptors — 29/29 tests |
| `crates/branchrt-cuda-sys` | CUDA driver/runtime FFI leaf crate, `DLManagedTensorVersioned` C-ABI exporter/deleter, retirement ring — 6/6 tests |
| `crates/branchrt-sched` | Memory-budget admission, chunk planning, deterministic RNG/ranking, Stage 2B conformal branch-and-verify, cancellation, trace export — 34/34 tests |
| `crates/branchrt-mcp` | Typed schema for 10 control-plane tools, `SchedulerExecutionService` over `branchrt-sched::Engine`, stdio MCP JSON-RPC 2.0 + CLI binary, proto schema-of-record — 23/23 tests |
| `crates/branchrt-py` | PyO3 bindings (`Engine`, `CallbackEngine`, `WorldEngine` native bridge, `dltensor_versioned` PyCapsule validator) — 20/20 Rust tests |
| `crates/branchrt-kernels` | K1 CUDA/cuda-oxide kernels, references, verification harnesses |
| `crates/branchrt-kernels/axial-rope-kv-rs` | Fused axial RoPE + KV append kernel |
| `crates/branchrt-kernels/traj-risk-rs` | K2 trajectory-risk reduction kernel + cutile-rs scaffold |
| `integrations/` | RoboJEPA / LeWM PushT / GeoSurg adapter contracts, Slurm validation scripts |
| `bench/` | Gate-0 Nsight Systems profiling evidence for the RoboJEPA-22M rollout |
| `reports/` | Archived benchmark JSON, sanitizer logs, cross-architecture evidence |
| `BRANCHRT_WRITEUP.md` | Full engineering narrative write-up |

Workspace: **126 tests passing** (`branchrt-arena`, `branchrt-core`, `branchrt-cuda-sys`, `branchrt-mcp`, `branchrt-py`, `branchrt-sched`), `clippy -D warnings` clean (including `branchrt-py --features python`), `cargo fmt --check` clean.

## Why this exists

Gate-0 Nsight profiling of a RoboJEPA-22M branching rollout on DGX Spark (GB10) showed that after fixing pure-Python mistakes (2.33–2.38× step-time reduction), the dominant remaining non-dense cost was cache motion: KV gather/scatter and RoPE+KV append. Trajectory-risk reduction is a smaller, workload-dependent target rather than a dominant RoboJEPA-22M hotspot. BranchRT implements these operations as single-launch, validated, bandwidth-aware kernels with a Rust control plane intended to enforce zero-silent-copy and memory-ledger invariants.

## Reproduce

Cluster validation scripts are in `integrations/cluster/` (`cuda_validate.sh` + per-cluster Slurm scripts). Each kernel crate has a `verify_*.py` harness (`--bench --out-json`) and a pure-Python reference implementation; see `reports/README.md` for the evidence index.

## License / status

Research-grade pre-1.0 software. Kernel specs in `crates/branchrt-kernels/SPEC_KV_GATHER_SCATTER.md`; architecture blueprint in `docs/architecture_blueprint.md` (revised architecture/status: [`docs/REVISED_ARCHITECTURE_2026-12-28.md`](docs/REVISED_ARCHITECTURE_2026-12-28.md)).
