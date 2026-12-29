# BranchRT execution write-up

Date: 2026-12-26  
Status: **DGX Spark + Aire L40S implementation evidence complete; Calder H200 post-opt job `1427560` completed (`2026-12-28T01:40:36Z`); HF/cutile/Isambard externally blocked**

## 1. What was built

BranchRT advanced from the approved planning stage into a working multi-component GPU runtime prototype:

1. **CUDA fallback kernels**
   - K1 `kv_gather_scatter`
   - fused axial RoPE + KV append
   - K2 `traj_risk_reduce` Mode A

2. **Rust kernel tracks**
   - K1 cuda-oxide implementation with lib/bin split, pointer-table support, vectorized dequant, validation, strict-finite propagation, and host deterministic backward
   - axial RoPE/KV cuda-oxide implementation with bit-exact selftests
   - K2 cutile-rs scaffold, blocked on CUDA/tileiras >= 13.2

3. **Unified Rust runtime workspace**
   - `branchrt-core`
   - `branchrt-arena`
   - `branchrt-sched`
   - `branchrt-mcp`
   - `branchrt-py`

4. **External adapter contracts and cluster staging**
   - RoboJEPA external shim/invariance runner
   - LeWM PushT inspect-before-run guard
   - GeoSurg synthetic PrefixReplayFallback
   - Calder/Aire/Isambard Slurm staging

The research repositories remained read-only. No HF publication, git commit, pull request, checkpoint deletion, or result deletion was performed.

## 2. Verification discipline

GPU and benchmark workloads were run remotely, not on the local workstation:

- DGX Spark / GB10 through `spark-1240-tailscale`
- Aire L40S through the already-authenticated Perch/WSL connection
- Calder H200 post-opt job `1427560` completed through the same Perch connection (`2026-12-28T01:40:36Z`; partial baselines/sanitizers — `torch.compile` baselines blocked on `Python.h`, `memcheck` only)

The final runtime workspace verification on Spark was:

| Check | Result |
|---|---|
| `cargo fmt --all -- --check` | PASS |
| `cargo test --workspace --offline` | PASS, 63 tests |
| `cargo clippy --workspace --all-targets --offline -- -D warnings` | PASS |
| `cargo check -p branchrt-py --features python --offline` | PASS |

Workspace test distribution:

| Crate | Tests |
|---|---:|
| `branchrt-core` | 7 |
| `branchrt-arena` | 10 |
| `branchrt-sched` | 28 |
| `branchrt-mcp` | 10 |
| `branchrt-py` Rust contract | 8 |
| **Total** | **63** |

## 3. Kernel correctness evidence

### K1 `kv_gather_scatter`

CUDA C++ fallback:

- GB10 parity: **38/38 PASS**
- Aire L40S parity: **38/38 PASS**
- memcheck/racecheck/initcheck/synccheck: zero errors on GB10
- Aire compact memcheck: zero errors, 24/24 compact checks

Rust cuda-oxide track:

- builds for `sm_121a`
- selftest PASS on implemented paths
- all four sanitizers zero errors on GB10
- pointer-table identity, vectorized dequant, small-group quant, validation, and strict-finite paths implemented

### Fused axial RoPE + KV append

CUDA C++ fallback:

- GB10 parity: **7/7 PASS**
- Aire L40S parity: **7/7 PASS**
- all four sanitizers clean on GB10
- Aire compact memcheck: zero errors, 3/3 compact checks

cuda-oxide track:

- GB10 selftest **8/8 PASS**
- fp32 bitwise exact in selftest
- fp16/bf16 bit parity against host round-to-nearest-even emulation

### K2 `traj_risk_reduce` Mode A

CUDA C++ fallback:

- GB10 parity: **11/11 PASS**
- Aire L40S parity: **11/11 PASS**
- all four sanitizers clean on GB10
- Aire compact memcheck: zero errors, 6/6 compact checks

Correctness included L1/L2/cosine metrics, fp32/fp16/bf16, valid-length masking, masked-NaN behavior, and valid-NaN propagation.

## 4. Performance results

### 4.1 K1 speedups

| Device/workload | Speedup |
|---|---:|
| GB10, 1B 40L B16 eager quant | 12.12x |
| GB10, 1B 40L B16 eager dequant | 6.12x |
| GB10, 22M 24L B32 eager quant | 12.18x |
| GB10, 22M 24L B32 eager dequant | 6.22x |
| L40S, 1B 40L B16 eager quant | 11.70x |
| L40S, 1B 40L B16 eager dequant | 6.42x |
| L40S, 22M 24L B32 eager quant | 11.59x |
| L40S, 22M 24L B32 eager dequant | 6.39x |

K1 is consistently strong across architectures. The similarity of speedups is less important than the absolute bandwidth evidence below.

### 4.2 Memory-bandwidth evidence

| Kernel/device | Effective bandwidth | Assessment |
|---|---:|---|
| K1 L40S dequant | about 670 GB/s | strong |
| K1 L40S quant (pre-opt `10234162` → opt `10234184`) | 490–501 → **702–710 GB/s** | opt scoped to contiguous `group_size=128` fast path |
| axial RoPE/KV L40S (job `10267615`, hoisted ptrs) | **686.8 GB/s** (`4.021 ms`) | 4/4 sanitizers green; scalar kernel tuning still pending |
| K2 L40S (job `10267615`, fair `fp16`) | **669.1 GB/s** (`3.820 ms`) | 4/4 sanitizers green; trails `torch.compile` (`3.434 ms`, `0.899x`) |
| axial RoPE/KV GB10 | 180–208 GB/s | reasonable for GB10 unified memory |
| K2 GB10 | 65 GB/s | correct and 10x faster than eager, but likely still has optimization headroom |
| K1 Rust cuda-oxide GB10 dequant | 170.8 GB/s | promising but below CUDA C++ fallback |
| K1 Rust cuda-oxide GB10 identity | 189.9 GB/s | promising but below CUDA C++ fallback |

L40S theoretical memory bandwidth is roughly 864 GB/s. Achieving around 670 GB/s means several kernels are operating around 75–80% of nominal peak, which is strong for memory-bound GPU kernels.

### 4.3 Latency highlights

| Kernel/device | Time |
|---|---:|
| axial RoPE/KV, GB10 original run | 13.255 ms |
| axial RoPE/KV, GB10 rerun | 15.414 ms |
| axial RoPE/KV, L40S (job `10267615`, hoisted pointer tables) | 4.021 ms |
| K2, GB10, B=1024 | 156.52 ms |
| K2, L40S, B=256 | 3.809 ms |

The K2 batch sizes differ, so wall-clock times should not be compared directly across devices. Effective bandwidth is the meaningful normalized comparison there.


### 4.4 `torch.compile` comparison on Aire L40S

Jobs `10234162` and `10234184` added `torch.compile` baselines and then optimized the K1 quant fast path. Compile-time warmup is excluded; these are steady-state measurements. The optimization is specific to the common contiguous `group_size=128` path: values are loaded once into registers before the warp amax reduction and packed back as four-byte int8 stores. Other group sizes and non-contiguous layouts still use the general fallback.

Final optimized comparison from job `10234184`:

| Workload | `torch.compile` | BranchRT CUDA | BranchRT vs compile |
|---|---:|---:|---:|
| K1 contiguous 1B quant | 0.889 ms, 672.5 GB/s | 0.852 ms, 702.0 GB/s | **1.044x — small BranchRT win** |
| K1 contiguous 1B dequant | 0.919 ms, 651.0 GB/s | 0.868 ms, 689.0 GB/s | **1.058x — small BranchRT win** |
| K1 contiguous 22M quant | 1.052 ms, 682.4 GB/s | 1.011 ms, 710.0 GB/s | **1.040x — small BranchRT win** |
| K1 contiguous 22M dequant | 1.098 ms, 653.7 GB/s | 1.070 ms, 670.6 GB/s | **1.026x — parity/small win** |
| K1 separate-layer pointer-table quant, compiled loop | 1.690 ms, 707.8 GB/s | 1.693 ms, 706.5 GB/s | **0.998x — parity** |
| K2 Mode A (job `10267615`, fair `fp16` input) | **3.434 ms** (~744 GB/s) | 3.820 ms, 669.1 GB/s | **0.899x — `torch.compile` ~10% faster** (pre-fix `1.797x` retired) |

How this should be presented:

- Do **not** lead with 6–16x speedups over eager PyTorch in a public post. They are real, but eager is not the right optimized baseline.
- Do lead with correctness, scoped sanitizer coverage (see `README.md` — GB10 & L40S now 4/4 tools on K1/RoPE/K2; H200 memcheck-only), and the approximately **670–710 GB/s** memory-bandwidth evidence on L40S for K1.
- After the group-128 fast-path fix, K1 quant is slightly faster than `torch.compile` on the tested contiguous shapes and compile-competitive for the tested separate-layer pointer-table loop. This is a narrow but real result, not a general claim for every shape/layout.
- K1 dequant is also slightly faster than compile at the tested shapes.
- The archived K2 `1.797x` result vs `torch.compile` is **retired**: fair `fp16` re-benchmarking (`10267615`) measured `torch.compile` at **`3.434 ms`** vs BranchRT K2 at **`3.820 ms`** (`0.899x`). Keep K2 out of HF Kernels Hub until/unless a Triton or vectorized CUDA rewrite beats Inductor.
- The BranchRT-specific value of K1 remains the fused topology—multi-layer pointer tables, gather/scatter validation, sentinel handling, and integration with arena state—not merely beating TorchInductor at dense elementwise math.

Artifacts: `reports/crossarch/aire-l40s-optimized-quant/`; the pre-optimization comparison is retained in `reports/crossarch/aire-l40s-torchcompile/`.
K1 post-optimization sanitizer sweep: Aire job `10234204` ran memcheck, racecheck, initcheck, and synccheck against the compact 27-check suite including the group-size-128 fast path. Results: 27/27 parity checks passed in each run; memcheck/initcheck/synccheck reported 0 errors; racecheck reported 0 hazards, 0 errors, and 0 warnings. Logs: `reports/crossarch/aire-l40s-full-sanitizers/`.


## 5. Interpretation: are these good scores?

Yes, with precise caveats.

The strongest evidence is not the 10x-style speedup by itself. Eager PyTorch baselines can be slow because they allocate temporary tensors and perform multiple unfused memory passes. The stronger evidence is correctness plus memory bandwidth: K1 dequant and K2 reach roughly **670 GB/s** on L40S, and axial RoPE/KV reaches **686.8 GB/s**. The `torch.compile` comparison also shows an important boundary: TorchInductor is already excellent at simple dense quant/dequant, so BranchRT only earns a performance claim after the optimized group-128 path was measured against it.

What is good now:

- CUDA C++ fallback correctness is strong across GB10 and L40S.
- L40S bandwidth is genuinely strong.
- sanitizer evidence is clean.
- the design scales from GB10 to a discrete datacenter GPU without semantic changes.

What is not yet proven:

- H200 `torch.compile` baselines and the remaining three sanitizer tools (only `memcheck` ran in Calder job `1427560`).
- K1 quant performance beyond the optimized contiguous group-size-128 fast path; other group sizes and non-contiguous layouts still need measurement or optimization.
- Rust cuda-oxide performance parity with the CUDA C++ fallback.
- cutile-rs correctness or performance, because compilation is toolchain-blocked.
- HF Kernel Hub packaging, because Nix/kernel-builder/HF authentication are absent.
- real checkpoint RoboJEPA invariance, because Isambard access is closed.
- real GeoSurg parity, because no runnable GeoSurg workload artifact exists.

## 6. Cross-architecture execution status

### DGX Spark / GB10

Completed. This was the primary development and verification target.

### Aire L40S

Completed successfully through Perch/WSL.

Final valid job: `10222840`

| Kernel | Result |
|---|---|
| K1 | 38/38 parity, memcheck zero errors |
| axial RoPE/KV | 7/7 parity, memcheck zero errors |
| K2 | 11/11 parity, memcheck zero errors |

Two harness issues were found and corrected:

1. The original K2 eager baseline OOMed on the 44 GiB L40S. The cross-architecture benchmark batch is now bounded to 256.
2. A Windows CRLF line-ending bug broke the shell wrapper on one rerun. The script was normalized to LF and the corrected job passed.

Artifacts: `reports/crossarch/aire-l40s/`

### Calder H200

Calder access through Perch is live. Job `1376449` failed due to CRLF line endings; pre-optimization job `1387192` completed and is preserved under `reports/crossarch/calder-h200/`.

Post-optimization job **`1427560` COMPLETED** on `2026-12-28T01:40:36Z` (`calder-h200-01`, CUDA `13.3.0`, `torch 2.8.0+cu126`, Python 3.9):
- Parity: K1 38/38, axial RoPE/KV 7/7, K2 11/11.
- Sanitizers: **`memcheck` only** (compact K1 27/27, RoPE 3/3, K2 6/6, 0 errors); `racecheck`/`initcheck`/`synccheck` were **not run**.
- K1 optimized `quant_i8` jumped 1.66–1.77x vs `1387192` (`665–684 GB/s`, ~14% of 4.8 TB/s HBM3e). Pointer-table single-launch identity hit `2,187 GB/s` (**1.90x vs `index_copy`**, **1.56x vs `slice_copy`**); 6D identity `2,536 GB/s`; dequant `2,531–2,572 GB/s`.
- All 5 `torch.compile` baselines failed due to missing `Python.h` headers in the Python 3.9 env; see `reports/crossarch/calder-h200-1427560/` and `reports/verification/AUDIT_2026-12-28.md`.

### Isambard GH200

Perch reports Isambard logins closed until **5 January 2027**. No Isambard job was submitted.

## 7. Runtime components

### `branchrt-arena`

Implemented:

- generation-checked handles
- immutable prefix slabs
- copy-on-write block tables
- ring buffer semantics
- bounded pinned staging
- event-ordered reclamation
- DLPack descriptor validation
- CPU/mock backend for deterministic tests

Evidence: 10/10 tests pass.

### `branchrt-sched`

Implemented:

- memory-budget admission
- chunk planning
- chunked executor
- deterministic index-keyed RNG
- cancellation at chunk/step boundaries
- FP32 deterministic scoring/ranking
- lowest-index tie-breaks
- reproducible trace export

Evidence: 28/28 tests pass.

### `branchrt-mcp`

Implemented:

- typed schema for all 10 control-plane tools
- structured error taxonomy
- proto schema-of-record
- MCP/CLI/gRPC transport seams
- path traversal rejection
- deterministic serde/schema tests

Evidence: 10/10 tests pass.

Important limitation: this is the typed schema and service seam, not yet a deployed networked MCP/CLI/gRPC server fleet.

### `branchrt-py`

Implemented:

- optional PyO3 feature
- Maturin package scaffold
- GIL-safe layering
- structured Python errors
- mock engine create/fork/execute/cancel path
- DLPack validation

Worker evidence before workspace integration: 8/8 Rust tests and 6/6 pytest tests passed on Spark. Workspace integration subsequently passed the final workspace checks.

## 8. Adapter status

### RoboJEPA

- pure-Python shim math parity exists
- checkpoint-agnostic runner interface exists
- real 22M checkpoint execution remains blocked on Isambard access and the repo-specific loader hook

### LeWM PushT

- inspect-before-run guard implemented
- accepts a real PushT config
- correctly refuses the contaminated DROID config with `input_dim=35`

### GeoSurg

- deterministic `PrefixReplayFallback` exists
- clearly labeled synthetic-only
- no real GeoSurg result is claimed because no runnable workload artifact exists

## 9. Repository organization

Important files:

| Path | Purpose |
|---|---|
| `BRANCHRT_WRITEUP.md` | this narrative write-up |
| `reports/FINAL_EXECUTION_REPORT.md` | formal evidence summary |
| `reports/MASTER_EXECUTION_STATUS.md` | stage ledger |
| `reports/README.md` | reports directory index |
| `reports/crossarch/CROSSARCH_STATUS.md` | cross-architecture status |
| `reports/reproducibility_manifest.json` | file manifest |
| `reports/SHA256SUMS.txt` | checksums |
| `reports/backup_latest.json` | latest archive metadata |
| `integrations/cluster/` | Calder/Aire validation scripts |
| `integrations/isambard/` | Isambard staging scripts |

## 10. Backups

Latest local archive metadata is in `reports/backup_latest.json`.

Most recent full local archive created during the cross-architecture update:

`D:\Backups\branchrt-crossarch-final-20261226T183035Z.zip`

SHA256:

`5c35d8068cf283aab94fa3c092e809392b9b9f5cba41d452588764bedf3644ef`

Spark backup:

`/home/aimsgroupuol/backups/branchrt-exec-final.tar.gz`

SHA256:

`2e814d1afd7226bdd23a8d8c77e7e6ceef23b2e1abc5153a0e22728a001789b7`

## 11. Recommended next steps

1. Generalize the K1 quant optimization beyond contiguous group-size-128 or clearly document that the compile-level performance claim is limited to that fast path.
2. Repair the Calder Python 3.9/`Python.h` env (ideally aligning PyTorch to `2.11`) and re-run fair fp16 K2, hoisted-pointer RoPE, and full 4-tool sanitizers on H200. The L40S re-run is complete (job `10267615`); only H200 remains.
3. If H200 confirms the same bandwidth pattern, treat the CUDA fallback kernels as cross-architecture validated, while keeping the quant fast-path scope explicit.
4. Tune the K1 Rust cuda-oxide dequant path toward the CUDA C++ fallback.
5. Provision a CUDA >= 13.2/tileiras environment or Nix kernel-builder environment before attempting K2 cutile compilation.
6. Complete HF login and install Nix/kernel-builder before any Kernel Hub build or publication.
7. After Isambard reopens, bind the RoboJEPA loader hook and run the staged real-checkpoint invariance job.
8. Implement actual networked MCP/CLI/gRPC frontends on top of the completed typed schema.

## 12. Untested adjacent connection: fixed-size light memory

A separate reviewer note mentions fixed-size per-room light memory of about **4.4 KB**. Copying that state when a robot rollout branches should be cheap, and it is conceptually the same class of small fixed-size state-replication problem BranchRT is designed to handle for model caches. This is **not measured** and must not appear in a public post as a result. The correct next step would be a small adapter-level benchmark measuring copy cost, branch scaling, and whether zero-copy or copy-on-write semantics matter at that size.
