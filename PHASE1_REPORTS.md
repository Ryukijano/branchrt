# BranchRT Phase-1 — Consolidated Reports & Artifacts

**Consolidated:** 2026-12-26 00:18 UTC (`Europe/London`)  
**Project folder:** `D:\Projects\branchrt\` (mirrored under `~/projects/branchrt/` on `spark-1240-tailscale`)

This is the index to every Phase-1 teammate report saved in the project folder.

| Teammate | Report / Evidence in this folder | Headline result | Mirror status |
|---|---|---|---|
| **BranchRT Runtime & Agent API** | [crates/branchrt-core/SPARK_VERIFY_RUST_1_95.md](crates/branchrt-core/SPARK_VERIFY_RUST_1_95.md) · raw log: [spark_verify_rust_1_95.log](crates/branchrt-core/spark_verify_rust_1_95.log) | **PASS** on Spark `aarch64`: `rustc/cargo 1.95.0`, `cargo test --workspace --offline` **7 passed / 0 failed** (exit `0`), `clippy -D warnings` **0 warnings / 0 errors** (exit `0`), zero code edits | Report + raw log present on both local and Spark |
| **BranchRT Kernels (CUDA Rust & HF)** | [crates/branchrt-kernels/BENCH_GB10_K1.md](crates/branchrt-kernels/BENCH_GB10_K1.md) · raw JSON: [bench_gb10_k1.json](crates/branchrt-kernels/bench_gb10_k1.json) · source: [`crates/branchrt-kernels/`](crates/branchrt-kernels/) | K1 CUDA C++ fallback **38/38 parity checks pass**; sanitizer table all clean; GB10 identity **228 GB/s** (`1.01×` `index_copy_`, `8.63×` `torch.cat`), fused `quant_i8_sym` **11.8–12.9×** vs eager; Rust `cuda-oxide 0.2.1` compiles natively for `sm_121a` and passes its implemented subset (pointer-table/dequant/tvm-ffi still pending) | Report + JSON + source present on both; binary artifacts remain on Spark only |
| **BranchRT Profiler & Gatekeeper** | [bench/GATE0_POSTFIX_NSYS.md](bench/GATE0_POSTFIX_NSYS.md) · [postfix_rollout_results.json](bench/postfix_rollout_results.json) · [postfix_per_range_summary.json](bench/postfix_per_range_summary.json) · `postfix_*_sum.csv` · script: [postfix_rollout_nsys.py](bench/postfix_rollout_nsys.py) | Post-fix `nsys` GB10: RoboJEPA-22M `B=128` **767.19 → 548.17 → 329.35 ms** (Mode A → B → B2); **K1 scope confirmed**, **K2 NO-GO** for time (0.4–2.0% share), **K3 NO-GO v0.1**, **residual RoPE + KV ≈ 23–26.5%** raw/RMSNorm-adjusted | All report/JSON/CSV artifacts + raw traces present on both |
| **Gate-0 baseline (earlier)** | [bench/GATE0_GB10_SUMMARY.md](bench/GATE0_GB10_SUMMARY.md) · [gb10_roofline_results.json](bench/gb10_roofline_results.json) · [gb10_roofline_probe.py](bench/gb10_roofline_probe.py) | GB10 roofline: DRAM triad **231.9 GB/s**, L2 copy **738.4 GB/s**, FP32 **19.14**, TF32 **43.91**, BF16 **98.02**, FP16 **95.57 TFLOPS** | Present on both |

## Raw profiler traces also copied into this folder

- [bench/postfix_gb10.nsys-rep](bench/postfix_gb10.nsys-rep) — `5,943,976` bytes, SHA-256 `e2fd970c6f32579d741b4ae2d6e415016928e103b31f3fe2f01a6e8bc3eb464c` (matches Spark)
- [bench/postfix_gb10.sqlite](bench/postfix_gb10.sqlite) — `15,716,352` bytes, SHA-256 `07b306fe2d905b9e1f0b4d2db9b4b6dc4ab45c9ead3591a66bfbf48098bb96b6` (matches Spark)

## Persistence notes

- **Profiler & Gatekeeper** wrote its report, raw JSON/CSV outputs, and script directly into `D:\Projects\branchrt\bench\` and Spark during its original run. The two raw trace binaries above were copied into the local folder during consolidation (checksums match Spark).
- **Kernels** wrote its code, raw benchmark JSON, and `BENCH_GB10_K1.md` into the local `crates\branchrt-kernels\` folder before its provider quota stopped it prior to a final chat reply. During consolidation `BENCH_GB10_K1.md` was mirrored to Spark and checksum-verified. The report's Compute Sanitizer results are recorded in Section 3; raw sanitizer console stdout was not persisted as a separate log file.
- **Runtime & Agent API** returned its verified results in chat but had not written a report file. Its follow-up was stopped by the provider quota, so the report was transcribed into `crates\branchrt-core\SPARK_VERIFY_RUST_1_95.md` from that verified handoff, and the exact console output was re-captured in `spark_verify_rust_1_95.log` from a read-only warm-cache rerun on Spark.
- SHA-256 verified identical on Windows and Spark: `PHASE1_REPORTS.md`, Runtime's report and raw log, Kernels' `BENCH_GB10_K1.md` and `bench_gb10_k1.json`, `bench/GATE0_POSTFIX_NSYS.md`, `bench/GATE0_GB10_SUMMARY.md`, and both raw profiler trace files (`postfix_gb10.nsys-rep`, `postfix_gb10.sqlite`).
