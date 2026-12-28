# Cross-architecture kernel validation

Updated: 2026-12-28 (synced to `reports/verification/AUDIT_2026-12-28.md` and Calder job `1427560`)

## Aire L40S — COMPLETED

Job `10222824` exposed a benchmark harness OOM after parity had already passed; job `10222835` exposed a Windows CRLF wrapper bug; corrected job **`10222840` COMPLETED** in 28 seconds. Only the final job is counted.

| Kernel | Parity | Benchmark | Sanitizers actually run |
|---|---:|---:|---|
| K1 | 38/38 PASS | quant 1B 11.71x, dequant 1B 6.42x; quant 22M 11.61x, dequant 22M 6.39x (vs eager) | original compact memcheck 24/24 (0 err); post-opt job `10234204` compact 27/27 all 4 tools (0 err / 0 haz) |
| axial RoPE/KV | 7/7 PASS | job `10267615` hoisted-pointer: **4.021 ms, 686.75 GB/s** (legacy `4.095 ms / 674.4 GB/s`) | **all 4 tools** (job `10267615`, compact 3/3: 0 errors / 0 hazards) |
| K2 | 11/11 PASS | job `10267615` fair `fp16`: **3.820 ms / 669.14 GB/s** vs `torch.compile` **3.434 ms** (`0.899x`), eager `50.281 ms` (`13.16x`) | **all 4 tools** (job `10267615`, compact 6/6: 0 errors / 0 hazards) |

Artifacts: `reports/crossarch/aire-l40s/` including Slurm stdout/stderr, JSON results, and raw memcheck logs.

## Calder H200 — COMPLETED (job `1427560`, partial baselines/sanitizers)

Job `1376449` failed instantly because the staged shell wrapper had CRLF line endings. Pre-optimization job `1387192` completed and is retained under `reports/crossarch/calder-h200/`. Post-optimization job **`1427560` COMPLETED** on `2026-12-28T01:40:36Z` on `calder-h200-01` (CUDA `13.3.0`, `torch 2.8.0+cu126`, Python 3.9 — software stack mismatch vs Aire/GB10 `torch 2.11.0`).

| Kernel / Workload | Parity | H200 Result (`1427560`) | % of 4.8 TB/s | Sanitizers actually run |
|---|---:|---:|---:|---|
| K1 `1B_40L_B16_T1_k1_quant_i8` | 38/38 | 0.878 ms / **681.23 GB/s** (1.77x vs `1387192`) | 14.2% | memcheck only, compact 27/27 (0 errors) |
| K1 `22M_24L_B32_T1_k1_quant_i8` | 38/38 | 1.049 ms / **684.16 GB/s** (1.77x vs `1387192`) | 14.3% | memcheck only, compact 27/27 (0 errors) |
| K1 `1B_40L_B32_T1_k1_ptrs_quant_i8` | 38/38 | 1.798 ms / **665.30 GB/s** (1.66x vs `1387192`) | 13.9% | memcheck only, compact 27/27 (0 errors) |
| K1 `1B_40L_B32_k1_ptrs_1launch` | 38/38 | 0.722 ms / **2,187.20 GB/s** (1.90x vs `index_copy`, 1.56x vs `slice_copy`) | 45.6% | memcheck only, compact 27/27 (0 errors) |
| K1 `1B_40L_6D_B16_T8_k1_identity` | 38/38 | 2.489 ms / **2,536.45 GB/s** (2.18x vs `index_copy`) | 52.8% | memcheck only, compact 27/27 (0 errors) |
| K1 `dequant_i8` (1B / 22M) | 38/38 | 2,531.13 / 2,571.77 GB/s | 52.7–53.6% | memcheck only, compact 27/27 (0 errors) |
| axial RoPE/KV | 7/7 | 3.937 ms / **701.39 GB/s** (legacy harness HtoD overhead) | 14.6% | memcheck only, compact 3/3 (0 errors) |
| K2 Mode A | 11/11 | 2.539 ms / **1,006.55 GB/s** (no `torch.compile`; legacy eager fp32 mismatch) | 21.0% | memcheck only, compact 6/6 (0 errors) |

All 5 `torch.compile` baselines failed on Calder `1427560` due to missing `Python.h` headers in the Python 3.9 env; `verify_k1_spark.py` now propagates compile errors nonzero. Artifacts: `reports/crossarch/calder-h200-1427560/`.

## Isambard GH200 — BLOCKED

Perch reports Isambard logins closed until 5 January 2027. No Isambard job was submitted.

## `torch.compile` comparison — Aire L40S

Job `10234184` validated the optimized contiguous group-size-128 K1 quant path. Steady-state compile warmup is excluded. K1 parity remained 38/38.

| Workload | torch.compile | BranchRT CUDA | BranchRT vs compile |
|---|---:|---:|---:|
| K1 contiguous 1B quant | 0.889 ms / 672.5 GB/s | 0.852 ms / 702.0 GB/s | 1.044x, small win |
| K1 contiguous 1B dequant | 0.919 ms / 651.0 GB/s | 0.868 ms / 689.0 GB/s | 1.058x, small win |
| K1 contiguous 22M quant | 1.052 ms / 682.4 GB/s | 1.011 ms / 710.0 GB/s | 1.040x, small win |
| K1 contiguous 22M dequant | 1.098 ms / 653.7 GB/s | 1.070 ms / 670.6 GB/s | 1.026x, parity/small win |
| K1 separate-layer quant, compiled loop | 1.690 ms / 707.8 GB/s | 1.693 ms / 706.5 GB/s | 0.998x, parity |
| K2 Mode A (job `10267615`, fair `fp16` input) | **3.434 ms** (~744 GB/s) | 3.820 ms / 669.1 GB/s | **0.899x — `torch.compile` ~10% faster** (pre-fix `1.797x` retired) |

Consequence: do not use eager-only 6–16x claims or the retired K2 `1.797x` comparison as headlines. On Aire L40S, **all 3 CUDA kernels now have 4/4 `compute-sanitizer` tools green** (K1 `10234204`, RoPE & K2 `10267615`). The optimized K1 group-128 fast path is compile-competitive to slightly faster at the tested L40S shapes, and K1 dequant is compile-competitive; K2's scalar CUDA kernel trails fair `fp16` `torch.compile` by ~10%. Artifacts for the fair re-run: `reports/crossarch/aire-l40s-fair-20261228/`.

Artifacts: `reports/crossarch/aire-l40s-optimized-quant/`; pre-optimization evidence is retained in `reports/crossarch/aire-l40s-torchcompile/`.

K1 post-optimization sanitizer sweep: Aire job `10234204` ran memcheck, racecheck, initcheck, and synccheck against the compact 27-check suite including the group-size-128 fast path. Results: 27/27 parity checks passed in each run; memcheck/initcheck/synccheck reported 0 errors; racecheck reported 0 hazards, 0 errors, and 0 warnings. Logs: `reports/crossarch/aire-l40s-full-sanitizers/`.
