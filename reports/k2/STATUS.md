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


## 2026-12-29 UTC Update — Task T5 Vectorized K2 Trajectory Risk (GB10 Verified)

- **Kernel changes (`crates/branchrt-kernels/traj-risk-rs/cuda/traj_risk_reduce.cu`):** Templated dtype+metric, `FastDiv32`, 16-byte `uint4`/`float4` vectorized loads with alignment+divisibility guard, warp/block reduction (`block_sum` for `METRIC_COS`), parallelized `k_combine` across `V <= 32`, and `__CUDACC_VER_*` dynamic version tag. `nvcc -O3 -arch=sm_121a -lineinfo -Xptxas=-v` reports `0` spills (`40–56` regs).
- **Spark GB10 fair verification (`reports/k2/gb10_k2_vec_fair_b256.json`, `fair_fp16_input_cast_inside_timed_callable_v1`, `B=256, T=5, V=2, P=300, D=1664`, `float16` `l1`, warmup=5, iters=20):**
  - Parity: **11/11 PASS**
  - Performance: **`10.125 ms` median (`10.053 ms` min) / `252.42 GB/s`** vs eager `150.481 ms` (**`14.86×`**) and vs `torch.compile` `10.109 ms` (**`0.998×`** parity; up from pre-T5 `65.32 GB/s`)
  - Compute Sanitizer (4/4): **6/6 compact PASS** with `0 errors / 0 hazards` (`reports/k2/logs/gb10_k2_vec_{memcheck,racecheck,initcheck,synccheck}.log`).
- **Cluster re-runs:** Aire L40S (`10267615` holds pre-T5 `0.899×` baseline) and Calder H200 (`1427560` holds pre-T5 baseline) have **not** re-run the vectorized K2 kernel yet.
