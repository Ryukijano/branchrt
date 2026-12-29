# Calder H200 `k_quant_i8_sym_g128_fast` Diagnosis & Spark Profiler Check (2026-12-29 UTC)

## 1. Profiler & Compiler Checks on DGX Spark (`NVIDIA GB10`, `sm_121a`, CUDA 13.0)

- **Nsight Compute (`ncu`) access check:** Running `/usr/local/cuda-13.0/bin/ncu` on `spark-1240-tailscale` failed with:
  `==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0.`
  Inspection of `/proc/driver/nvidia/params` confirmed `RmProfilingAdminOnly: 1`. Hardware counter collection via `ncu` on Spark therefore requires cluster/host admin configuration (`NVreg_RestrictProfilingToAdminUsers=0`) and was stopped cleanly at that permission boundary.
- **`nvcc -O3 -arch=sm_121a -lineinfo -Xptxas=-v` resource check (`kv_gather_scatter.cu`):**
  - `k_quant_i8_sym_g128_fast<1>`: `0 bytes stack frame`, `0 bytes spill stores`, `0 bytes spill loads`, `40 registers`, `0 barriers`
  - `k_quant_i8_sym_g128_fast<0>`: `0 bytes stack frame`, `0 bytes spill stores`, `0 bytes spill loads`, `36 registers`, `0 barriers`
  - `k_dequant_i8_sym_vec16<1>`: `0 bytes stack frame`, `0 bytes spill stores`, `0 bytes spill loads`, `39 registers`, `0 barriers`
  - `k_dequant_i8_sym_vec16<0>`: `0 bytes stack frame`, `0 bytes spill stores`, `0 bytes spill loads`, `40 registers`, `0 barriers`
  - Conclusion: register spilling is **not** the cause of the H200 throughput gap.

## 2. Observed Cross-Architecture K1 Benchmark Pattern

All numbers below come directly from `reports/k1/gb10_k1_g128_clean.json`, `reports/crossarch/aire-l40s/aire-l40s_k1.json`, and `reports/crossarch/calder-h200-1427560/calder-h200_k1.json` (38/38 parity passed on all three hosts):

| Benchmark Case (`0.598 GB` / `0.7175 GB` R+W) | Spark GB10 (Clean) | Aire L40S (`10222840`) | Calder H200 (`1427560`) |
|---|---|---|---|
| `1B_40L_B16_T1_k1_quant_i8` | `2.474 ms` (`241.74 GB/s`, `1.022×` vs compile) | `1.211 ms` (`493.64 GB/s`) | `0.878 ms` (`681.23 GB/s`, ~14.2% of 4.8 TB/s HBM3e) |
| `1B_40L_B16_T1_k1_dequant_i8` | `2.628 ms` (`227.53 GB/s`, `0.980×` vs compile) | `0.892 ms` (`670.57 GB/s`) | `0.236 ms` (`2531.13 GB/s`) |
| `22M_24L_B32_T1_k1_quant_i8` | `2.974 ms` (`241.25 GB/s`, `1.032×` vs compile) | `1.451 ms` (`494.35 GB/s`) | `1.049 ms` (`684.16 GB/s`) |
| `22M_24L_B32_T1_k1_dequant_i8` | `3.071 ms` (`233.63 GB/s`, `1.008×` vs compile) | `1.071 ms` (`670.23 GB/s`) | `0.279 ms` (`2571.77 GB/s`) |
| `1B_40L_6D_B16_T8_k1_identity` | `26.860 ms` (`235.02 GB/s`) | `9.377 ms` (`673.17 GB/s`) | `2.489 ms` (`2536.45 GB/s`) |

- **Key asymmetry:** On the **exact same `0.598 GB` and `0.7175 GB` tensor volumes** on Calder H200, `k1_dequant_i8` hits **2,531–2,572 GB/s** (`3.7×` faster than `k1_quant_i8` at **681–684 GB/s**). Meanwhile on GB10 (~232 GB/s LPDDR5x STREAM triad), `k1_quant_i8` is completely memory-saturated at **241.3–241.7 GB/s**.

## 3. Code-Level Diagnosis (`crates/branchrt-kernels/cuda/kv_gather_scatter.cu`)

Inspecting `kv_gather_scatter.cu` alongside the three-GPU progression indicates `k_quant_i8_sym_g128_fast` becomes instruction/latency-bound rather than HBM-bound once HBM bandwidth scales to H200's 4.8 TB/s:

1. **8-byte loads / 4-byte stores (`load4_contiguous` / `store4_packed_i8`):** Unlike `k_dequant_i8_sym_vec16` (16-byte loads, 32-byte stores, zero cross-lane shuffles), `k_quant_i8_sym_g128_fast` assigns 4 fp16/bf16 elements (8 bytes via `ushort4`) per lane and emits one `uint32_t` (4 bytes) per lane plus a 1-lane `sc_layer[sc_off]` write per warp.
2. **Per-element ALU + 5-round warp shuffle overhead:** Every lane performs NaN/Inf predicates, `fabsf`, a 5-stage `__shfl_xor_sync` tree (`16..1`), reciprocal scale division, `rintf`, `fminf`/`fmaxf`, and runtime integer modulo/division index decomposition across layers/ops/groups. At ~230 GB/s (GB10) this fits under the memory roof; at 4,800 GB/s (H200) ALU + shuffle issue latency and partial-line stores cap effective throughput near `~680 GB/s`.
3. **Missing H200 Inductor baseline:** In Calder job `1427560`, all 5 `torch.compile` cases failed with `InductorError` due to missing `/usr/include/python3.9/Python.h`, so we do not yet have H200 `torch.compile` quantization numbers for direct comparison.

## 4. Next Actions for Task T7 (Calder H200)

1. Re-run `verify_k1_spark.py --bench` on Calder using a Python 3.10+ environment with `Python.h` headers available (`torch.compile` baseline) alongside `racecheck`/`initcheck`/`synccheck`.
2. If cluster `ncu` counters are enabled on a Calder compute node, capture `sm__throughput`, `dram__throughput`, and warp stall reasons for `k_quant_i8_sym_g128_fast`.
3. Prototype a 16-byte (`uint4` / 8× `__half2`) `FastDiv32` variant of `k_quant_i8_sym_g128_fast` and benchmark head-to-head on H200 against `torch.compile`.
