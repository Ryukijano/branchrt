# K2 Mode A — GB10 status (2026-12-26)

Scope: `crates/branchrt-kernels/traj-risk-rs` only. All compute ran remotely on
`spark-1240-tailscale` (NVIDIA GB10, sm_121a, CUDA 13.0.88, torch 2.11.0+cu130 in
`~/aimsenv`). No GPU/benchmark work ran on the Windows host.

## Verdict

- **CUDA C++ fallback (`cuda/traj_risk_reduce.cu`): DONE.** Parity 11/11,
  benchmark ~9.99× over eager fp32, all four compute-sanitizer tools clean.
- **cuTile Rust port (`cutile-rs/`): scaffold only, BLOCKED.** Spark has
  CUDA 13.0.88, no `tileiras`, no `cuda.tile`, no Nix; `build.toml` requires
  `tileiras-minver = "13.2"`. Not compiled. No system mutation performed.

## Exact commands (run on spark-1240-tailscale)

```bash
# sync (from Windows host)
tar czf - --exclude='__pycache__' --exclude='build' --exclude='reports' . | \
  ssh spark-1240-tailscale "cd ~/projects/branchrt/crates/branchrt-kernels/traj-risk-rs && tar xzf -"

# build
cd ~/projects/branchrt/crates/branchrt-kernels/traj-risk-rs && bash build_spark.sh
# -> build/libtraj_risk_reduce.so (1.2M), nvcc -arch=sm_121a -O3 -lineinfo

# parity + bench
~/aimsenv/bin/python verify_spark.py --so build/libtraj_risk_reduce.so \
  --bench --out-json reports/k2_gb10.json

# sanitizers (compact parity mode)
for tool in memcheck racecheck initcheck synccheck; do
  /usr/local/cuda-13.0/bin/compute-sanitizer --tool $tool --error-exitcode 9 \
    ~/aimsenv/bin/python verify_spark.py --sanitizer-only \
    --so build/libtraj_risk_reduce.so \
    --out-json reports/logs/k2_${tool}.log.json > reports/logs/k2_${tool}.log 2>&1
done
```

## Parity (full mode, `reports/k2_gb10.json`)

11/11 PASS — l1/l2/cosine × fp32/fp16/bf16 (score max err ≤ 4.8e-07 fp32,
≤ 2.4e-07 fp16/bf16) + `masked_nan_ignored` + `valid_nan_propagates`.

## Benchmark (B=1024, T=5, V=2, P=300, D=1664, fp16, l1, γ=0.9)

- fused kernel: **median 156.52 ms** (min 152.89, max 162.10)
- eager fp32 reference: median 1564.04 ms
- speedup **9.99×**; traffic 10.22 GB → effective **65.3 GB/s**

## Sanitizers (compact parity, 6/6 checks each, rc=0)

- memcheck: `ERROR SUMMARY: 0 errors`
- racecheck: `0 hazards displayed (0 errors, 0 warnings)`
- initcheck: `0 errors`
- synccheck: `0 errors`

Raw logs: `reports/logs/k2_{memcheck,racecheck,initcheck,synccheck}.log`
(mirrored locally under `reports/k2/logs/`).

## Notes / remaining gaps

- Cosine in the kernel uses an exact per-token (per-`p`) path matching the
  reference; a dead flattened-cosine code path remains in the `.cu` (unreachable)
  and could be deleted for clarity.
- Bench memory well under the 25 GiB pressure bound (z is ~10.2 GB fp16;
  peak observed well below that + eager fp32 transient).
- cutile-rs unblock conditions: CUDA toolkit ≥ 13.2 (tileiras) or a Nix
  `kernel-builder` environment on the CUDA ≥ 13.2 host.
