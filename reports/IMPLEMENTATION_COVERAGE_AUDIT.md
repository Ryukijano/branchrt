# BranchRT implementation coverage audit

Date: 2026-12-31 UTC
Repository baseline audited: `main` `202d2a9` plus the RoPE provenance, evidence-integrity, and newly registered `branchrt-mcp` executable-target changes described below. The older `f293f92` references in prior reports are historical CI/report evidence, not the audited base.

This audit closes the package-coverage question directly. An item is **implemented** only when source plus executable or test evidence exists in the repository. Items that cannot honestly be claimed are closed as **retired/no-go**, **externally blocked**, or **held pending explicit publication approval**. They are not silently dropped.

## Legend

- **IMPLEMENTED** — source and local/remote test evidence exist.
- **IMPLEMENTED_WITH_CONCERNS** — core contract is implemented and tested, but one or more non-blocking portability/publication caveats remain recorded.
- **EXTERNALLY_BLOCKED** — implementation/evidence cannot be produced without credentials, hardware access, or unavailable upstream system software.
- **RETIRED / NO-GO** — the original idea was rejected by measured evidence or explicit architectural scope.
- **HELD_FOR_APPROVAL** — artifact is ready or scaffolded locally but publication is deliberately not performed because the repository rules require explicit human approval.

## Coverage matrix

| Plan item / idea | Closure status | Evidence and exact remaining truth |
|---|---|---|
| Gate-0 GB10 roofline, DRAM/L2/FP32/FP16/FP8 measurements | **IMPLEMENTED** | `PLAN.md` Phase 0 and frozen Phase-1 reports record measured roofline (`231.9 GB/s` DRAM triad, `738.4 GB/s` L2 copy) and zero-OOM execution. |
| Gate-0 KV-cache allocation/eviction microbench and decision | **IMPLEMENTED** | `PLAN.md` Phase 0 records `roll_index`/`torch.cat` multi-GiB copying versus single-slot update cost. |
| Gate-0 GO/NO-GO kernel shortlist | **IMPLEMENTED** | `docs/v01_kernel_shortlist.md`; conditional promotion rules are reflected in kernel status reports. |
| Pure-Python RoboJEPA baseline wins: GPU SO(3) pose update, cached RoPE tables, in-place ring buffer | **IMPLEMENTED_WITH_CONCERNS** | `integrations/robojepa/cached_rope_pose.py`, `shim.py`, `verify_invariance.py`, and adapter status report document synthetic parity. Real-checkpoint promotion still depends on Stage 1B evidence; no separate post-fix `nsys` sweep is claimed. |
| K1 CUDA C++ fallback `branch_kv_gather_scatter` | **IMPLEMENTED** | `reports/k1/STATUS.md` and `reports/MASTER_EXECUTION_STATUS.md`: 38/38 parity on GB10, 4/4 sanitizer tools clean on GB10 and L40S; post-vectorization GB10/L40S benchmark evidence recorded. |
| K1 cuda-oxide Rust implementation | **IMPLEMENTED_WITH_CONCERNS** | Rust selftest and sanitizer evidence exists on GB10, but it is not a torch-callable ABI replacement and not 38/38 pytest parity. This is explicitly a development track, not the shipped artifact. |
| K1 HF/kernel-builder packaging | **EXTERNALLY_BLOCKED / HELD_FOR_APPROVAL** | `build.toml`, `flake.nix`, `CARD.md`, tests and benchmark scaffolds exist. Spark lacks Nix, `hf-kernel-builder`, and `tvm-ffi`; publication additionally requires explicit user approval. CI has a `upload=false` HF kernel-build pass recorded in `MASTER_EXECUTION_STATUS.md`. |
| K2 trajectory-risk CUDA kernel | **IMPLEMENTED** | `reports/k2/STATUS.md`: 11/11 parity, 4/4 sanitizers clean, vectorized GB10 `252.42 GB/s`; L40S post-vectorization evidence in master status. |
| K2 custom kernel as a replacement for compiler-generated code | **RETIRED / NO-GO as a universal claim; retained as a parity backend** | Fair fp16 evidence shows `0.998×` versus `torch.compile` on GB10 and `0.982×` on L40S. This does not clear a decisive custom-CUDA win, so the package must not claim custom-K2 superiority. The correct closure is Inductor-first deployment with BranchRT CUDA retained as validated evidence/backend. |
| K2 `cutile-rs` implementation | **EXTERNALLY_BLOCKED / RETIRED for this package cycle** | `reports/k2/STATUS.md`: scaffold only; Spark CUDA is 13.0.88 while the tileiras path requires CUDA >=13.2 and Nix/tileiras are absent. No system mutation is authorized. The verified `.cu` fallback is the package artifact. |
| Axial RoPE+KV CUDA kernel | **IMPLEMENTED** | `reports/rope/STATUS.md`: 7/7 parity, vectorized GB10 `230.11 GB/s`, 4/4 sanitizers clean; v3 L40S/RTX evidence in master status. |
| Axial RoPE cuda-oxide Rust implementation | **IMPLEMENTED_WITH_CONCERNS** | Rust-track selftest evidence exists; benchmark/sanitizer coverage is incomplete and ABI is stacked-layer rather than pointer-table. It is not the artifact of record. |
| Axial RoPE benchmark provenance and benchmark-fairness evidence | **IMPLEMENTED** | `verify_spark.py` embeds `benchmark_seed`, controlled `gatekeeper_provenance_v1`, kernel `.so` SHA-256, CUDA/toolchain/model/seed/arch fields, static hoisting checks, exact schema/type validation, and rejects environment/secret dumping. Current CPU self-test evidence: `self-test PASS: CPU pointer-table/reference checks + static benchmark hoisting checks`. |
| Frozen evidence artifact integrity and pregate lane coverage | **IMPLEMENTED** | `crates/branchrt-kernels/reference/test_evidence_artifacts.py` validates the four archived GB10 sanitizer payloads, both RoPE provenance artifacts, the SHA-256 sidecar against live bytes, Spark build/benchmark/schema invariants, and structural/path-safety invariants for all 78 entries of the Rust copy-fidelity manifest. gstack literal discovery now maps every touched axial-RoPE harness/report file plus the four `reports/rope/gb10_rope_v3_*check.json` files and `reports/rust_workspace_sha256.local.txt` to that test lane; the prior no-lane artifact findings are resolved. |
| Benchmark/provenance schema relationship | **IMPLEMENTED** | No downstream consumer of `gatekeeper_provenance_v1` was found, so the Python harness now explicitly documents it as the benchmark-artifact schema of record and validates its exact schema/key/type contract in `--self-test`. The control-plane `Provenance` remains the smaller `branchrt.core.v0.1` API/trace contract; the schemas are intentionally related by canonical field names but are not the same artifact schema. |
| Workspace zero-CUDA core contracts (`branchrt-core`) | **IMPLEMENTED** | Root workspace, typed IDs, policies, five-bucket memory ledger, manifests, schemas; Linux workspace evidence in master status. Architecture normalization is explicit and tested: control-plane `sm_tag()` is `sm_121`, while the GB10 CUDA compilation target is `sm_121a`. |
| `branchrt-arena` immutable slabs / CoW / reclamation fixes | **IMPLEMENTED** | `reports/gate1a/COW_REFCOUNT_STATUS.md`, `reports/gate1bc/RELEASE_STATUS.md`, and T3 remediation evidence cover async staging release, D2D copy, event-gated reclamation, pruning, and drop safety. |
| `branchrt-sched` chunk planner, deterministic ranking, cancellation, conformal support | **IMPLEMENTED** | `branchrt-sched` tests and master-status workspace test count; conformal calibration/envelope/pruning module exists in the crate. |
| `branchrt-py` PyO3/DLPack binding | **IMPLEMENTED_WITH_CONCERNS** | Linux abi3 wheel build, 26 passed + 6 skipped packaging tests, and 9/9 CUDA DLPack capsule tests recorded in master status. Windows Rust verification remains environment-blocked. |
| `branchrt-mcp` typed 10-tool schema and validation | **IMPLEMENTED** | `reports/mcp/STATUS.md`, `tests/schema_tests.rs`; 10/10 schema tests and proto parity. |
| `branchrt-mcp` scheduler-backed service | **IMPLEMENTED** | `tests/scheduler_service_tests.rs`; Spark verification: 7/7 scheduler-service tests passed. |
| MCP stdio JSON-RPC transport and CLI executable | **IMPLEMENTED in this pass** | `crates/branchrt-mcp/src/bin/branchrt-mcp.rs` registered through `[[bin]]`; the source file itself was already tracked and is byte-identical to `HEAD`. Spark `cargo test -p branchrt-mcp --offline`: **1+5+7+10 passed, 0 failed**. Direct smoke: `list-tools` emitted 10 tools; `call discover_capabilities {}` returned valid JSON; stdio initialize/tools-list returned protocol `2024-11-05` server info and 10 tools. |
| Stateful multi-call MCP process semantics | **IMPLEMENTED** | stdio process keeps one `SchedulerExecutionService` instance alive across lines; subprocess coverage in `dispatch_and_stdio_tests.rs`. One-shot CLI calls intentionally use a fresh process-local service. |
| Networked MCP HTTP server | **RETIRED for this package cycle** | The implementable package surface is stdio MCP/CLI. No HTTP transport was specified as a hard acceptance gate; retaining it would duplicate transport semantics without additional schema coverage. |
| Networked gRPC server | **EXTERNALLY_BLOCKED / RETIRED for this package cycle** | `proto/branchrt/v1/branchrt.proto` and text parity tests are implemented. A real `tonic` server would require new dependencies and runtime scope not present in the zero-dependency transport slice. The proto remains the integration contract; the networked server is not claimed. |
| RoboJEPA adapter seam | **IMPLEMENTED** | Stage 1B real-checkpoint native `WorldEngine` E2E evidence in master status: zero leak, zero host copies/syncs, chunk invariance, top-1 match. |
| Cosmos3 adapter seam | **IMPLEMENTED_WITH_CONCERNS** | Stage 1C native E2E evidence exists for Cosmos3-Edge patched-layer probe. Full generation quality and full 36-layer Nano runtime load are explicitly not claimed. |
| LeWM PushT adapter seam | **IMPLEMENTED_WITH_CONCERNS** | `integrations/lewm/pusht_native_adapter.py` and tests recorded; real deployment depends on model assets/environment. |
| GeoSurg adapter | **EXTERNALLY_BLOCKED / SYNTHETIC-ONLY** | `reports/adapters/STATUS.md` says no checkpoint/env/eval entry exists upstream. Only labeled synthetic contract and deterministic prefix replay are implementable. |
| Conformal prediction/pruning support | **IMPLEMENTED_WITH_CONCERNS** | `branchrt-sched` contains conformal calibration/envelope/nonconformity/pruning machinery and Stage 2B conformal CLI evidence is recorded. Continuous production batching is not claimed. |
| Continuous batching / dynamic branch pruning as a full serving system | **RETIRED for this package cycle** | The implemented scheduler is branch-parallel with deterministic admission, cancellation, chunking, and conformal pruning primitives. The open-ended serving-system interpretation exceeds the v0.3 typed control-plane gate. |
| Cross-architecture Aire L40S validation | **IMPLEMENTED** | Master status records Aire L40S jobs including post-vectorization `10299166` and RoPE v3 `10299393`: parity and sanitizer evidence for all three kernels. |
| Cross-architecture Calder H200 validation | **EXTERNALLY_BLOCKED** | Older H200 job `1427560` completed with partial coverage; newer `1547985` was submitted but requires fresh Duo/login access to collect final results. |
| Isambard GH200 validation | **EXTERNALLY_BLOCKED** | Suspended until 2027-01-05; login-node/Clifton access is external. |
| CI wheel/build validation | **IMPLEMENTED** | Master status records GitHub Actions `BranchRT CI` pass and HF kernel-build `upload=false` pass. |
| v1.0 mdBook/clean-environment install smoke documentation | **EXTERNALLY_BLOCKED / NOT REQUIRED for v0.3 closure** | No mdBook acceptance gate appears in the reconstructed executable plan. Packaging/install smoke evidence is represented by CI and wheel tests instead. |
| Hugging Face/PyPI/crates publication | **HELD_FOR_APPROVAL** | Repository rules prohibit publication without human confirmation. Local scaffolds/CI evidence exist; no public artifact mutation occurred. |
| Windows host Rust verification | **EXTERNALLY_BLOCKED (environment)** | `cargo check -p branchrt-mcp --offline` fails before crate compilation because `link.exe` rejects object operands; this is the known Windows toolchain problem, not a BranchRT regression. Spark verification is authoritative. |

## Package-level closure decisions made here

1. **The missing user-facing transport was a real gap and is now closed.** The schema, tests, and binary source file were present, but the binary target was not registered in the local workspace manifest. The existing `crates/branchrt-mcp/src/bin/branchrt-mcp.rs` source is byte-identical to `HEAD`; the implemented fix is the `branchrt-mcp` `[[bin]]` registration plus verification.
2. **K2 must not be oversold.** The fair benchmark retires any universal "custom K2 beats torch.compile" claim. The package keeps the kernel as a validated implementation and evidence artifact while using Inductor as the performance baseline.
3. **cutile-rs is not implementable on the declared Spark toolchain.** It remains scaffolded and externally blocked by CUDA/tileiras/Nix availability.
4. **Networked gRPC/HTTP are outside the closed stdio/CLI package surface.** Their schemas/seams remain for future integration, but this package cycle does not claim them.
5. **Publication is intentionally not completion-blocked.** The human approval gate is stronger than the package gate; publication remains held.
6. **GB10 architecture normalization is intentional.** `sm_121` is the canonical control-plane/device architecture tag; `sm_121a` is the architecture-specific nvcc compilation target. `DeviceArch::cuda_compile_target()` and contract assertions now make that distinction executable rather than implicit.
7. **Dirty-tree provenance is conservative, not causal.** Benchmark artifacts record `git_dirty`, `git_status_entry_count`, and `git_provenance_source` without filenames or secrets. They do not infer whether dirt came from the harness or unrelated edits; clean-snapshot attestation requires the controlled stamping variables documented in `verify_spark.py`.

## Final mechanical verification evidence

- Audited repository base: `main` `202d2a9fb2bf1f4b0e8fd5c6d7021f1d8a7f3060`; older `f293f92` references are historical report/CI evidence, not the audited base.
- Spark copy fidelity before Rust verification: `reports/rust_workspace_sha256.local.txt` contains 78 Rust/workspace manifest entries; remote comparison reported `entries=78 missing=0 mismatched=0`.
- Spark command sequence on the hash-identical copy: `cargo fmt --all -- --check`, `cargo test --workspace --offline`, and `cargo clippy --workspace --all-targets --offline -- -D warnings` all exited 0.
- Workspace test count recomputed from the complete Spark log: **126 passed, 0 failed** (additional zero-test doc/bin targets are not counted as passed tests).
- Windows host Python checks: `python -m py_compile crates/branchrt-kernels/axial-rope-kv-rs/verify_spark.py` passed; `python crates/branchrt-kernels/axial-rope-kv-rs/verify_spark.py --self-test` printed `self-test PASS: CPU pointer-table/reference checks + static benchmark hoisting checks`; `pytest crates/branchrt-kernels/reference -q` passed **43/43**, including four evidence-artifact tests.
- `git diff --check` exited 0 after whitespace/line-ending normalization. All six newly preserved JSON evidence artifacts parse as JSON; the provenance SHA-256 sidecar matches `axial_rope_provenance_gb10_20261231T073728Z.json` (`800bd8d4ef0a5045ca9376b9563fad9566243d6fa474264a180cd2ef99c17d9d`).
- gstack pregate explain after adding the evidence-artifact lane no longer reports any touched file with no test lane. It still exits red on this Windows host because `cargo test` reaches the known `link.exe` object-operand toolchain failure and the lane invokes nonexistent `python3`; direct `python -m pytest` passes. Neither failure is a BranchRT source regression.

## Remaining non-code external gates

- Fresh Calder/Aire Duo login for collecting or rerunning cluster jobs, especially H200 `1547985` and post-T5/T6 reruns.
- Isambard/Clifton renewal and GH200 availability after 2027-01-05.
- CUDA >=13.2/tileiras/Nix environment if anyone chooses to reopen the `cutile-rs` track.
- Explicit user authorization for Hugging Face, PyPI, crates.io, or any other public release.
