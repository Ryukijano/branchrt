# Cross-architecture kernel validation

Updated: 2026-12-26 18:35 UTC

## Aire L40S — COMPLETED

Job `10222824` exposed a benchmark harness OOM after parity had already passed; job `10222835` exposed a Windows CRLF wrapper bug; corrected job **`10222840` COMPLETED** in 28 seconds. Only the final job is counted.

| Kernel | Parity | Benchmark | Memcheck |
|---|---:|---:|---|
| K1 | 38/38 PASS | quant 1B 11.71x, dequant 1B 6.42x; quant 22M 11.61x, dequant 22M 6.39x | 0 errors, compact 24/24 |
| axial RoPE/KV | 7/7 PASS | 4.095 ms, 674.4 GB/s | 0 errors, compact 3/3 |
| K2 | 11/11 PASS | 3.809 ms, 10.08x vs eager, 671.0 GB/s | 0 errors, compact 6/6 |

Artifacts: `reports/crossarch/aire-l40s/` including Slurm stdout/stderr, JSON results, and raw memcheck logs.

## Calder H200 — SUBMITTED, NOT A RESULT

Job `1376449` failed instantly because the staged shell wrapper still had CRLF line endings on Calder. The LF-normalized wrapper was resubmitted as job `1387192`; it is currently pending with reason `Priority` and unknown start time. No H200 performance or correctness result is claimed.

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
| K2 Mode A | 6.809 ms | 3.790 ms / 674.4 GB/s | 1.797x, win |

Consequence: do not use eager-only 6–16x claims as the headline. The optimized K1 group-128 fast path is compile-competitive to slightly faster at the tested shapes, K1 dequant is compile-competitive, and K2 remains meaningfully faster than torch.compile at the tested shape. The quant claim is scoped to contiguous `group_size=128`; other layouts use the general fallback.

Artifacts: `reports/crossarch/aire-l40s-optimized-quant/`; pre-optimization evidence is retained in `reports/crossarch/aire-l40s-torchcompile/`.

K1 post-optimization sanitizer sweep: Aire job `10234204` ran memcheck, racecheck, initcheck, and synccheck against the compact 27-check suite including the group-size-128 fast path. Results: 27/27 parity checks passed in each run; memcheck/initcheck/synccheck reported 0 errors; racecheck reported 0 hazards, 0 errors, and 0 warnings. Logs: `reports/crossarch/aire-l40s-full-sanitizers/`.
