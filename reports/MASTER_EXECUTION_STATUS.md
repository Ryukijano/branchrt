# BranchRT master execution status

Updated: 2026-12-28 (synced to `reports/verification/AUDIT_2026-12-28.md`)

| Stage | Status | Evidence |
|---|---|---|
| 0. Backups, skills, preflight | **DONE_WITH_CONCERNS** | `STAGE0_PREFLIGHT.json`, `SKILLS_TRANSFER.md`; HF/Nix absent. |
| 1. K1 v0.1.1 | **DONE_WITH_CONCERNS** | `reports/k1/STATUS.md`; CUDA 38/38 + sanitizers clean on GB10 (4/4) & L40S (4/4 compact 27/27); H200 memcheck only (compact 27/27); Rust selftest/sanitizers clean on GB10; HF scaffold unevaluated. |
| 2. Axial RoPE/KV | **DONE_WITH_CONCERNS** | `reports/rope/STATUS.md`; CUDA 7/7; **4/4 sanitizers on GB10 & L40S (`10267615`)**, memcheck only on H200; hoisted-pointer L40S **`4.021 ms / 686.75 GB/s`** (scalar kernel tuning pending); cuda-oxide 8/8 (unsanitized). |
| 3. K2 Mode A | **DONE_WITH_CONCERNS** | `reports/k2/STATUS.md`; CUDA 11/11; **4/4 sanitizers on GB10 & L40S (`10267615`)**, memcheck only on H200; fair `fp16` L40S: **`torch.compile` 3.434 ms vs BranchRT 3.820 ms (`0.899x`)** — pre-fix `1.80x` retired; cutile blocked on CUDA/tileiras >=13.2. |
| 4. Cross-arch + HF Hub | **DONE_WITH_CONCERNS** | `reports/crossarch/CROSSARCH_STATUS.md`: Aire L40S `10222840`/`10234184`/`10234204` done; Calder H200 **`1427560` COMPLETED** (5 `torch.compile` baselines failed on missing `Python.h`, memcheck only); Isambard closed until 2027-01-05; HF/Nix absent. |
| 5. v0.2 arena/sched/PyO3 | **DONE_WITH_CONCERNS** | Audit F2 (DLPack flags/bool) and F3 (CoW refcounts) remediated locally in `branchrt-arena`, `branchrt-py`, `branchrt-cuda-sys` (`reports/gate1a/COW_REFCOUNT_STATUS.md`, `reports/gate1bc/RELEASE_STATUS.md`); uncommitted, wheel build & end-to-end async integration pending. |
| 6. v0.3 adapters + MCP schema | **DONE_WITH_CONCERNS** | `reports/mcp/STATUS.md`, `reports/adapters/STATUS.md`; schema/adapters/staging done, networked transports and real GeoSurg absent. |
| 7. Repro bundle | **DONE** | `reports/FINAL_EXECUTION_REPORT.md`, `reports/reproducibility_manifest.json`, `reports/SHA256SUMS.txt`, `reports/backup_latest.json`. |

Final local backup metadata: see `reports/backup_latest.json`.

Final Spark backup: `/home/aimsgroupuol/backups/branchrt-exec-final.tar.gz` SHA256 `2e814d1afd7226bdd23a8d8c77e7e6ceef23b2e1abc5153a0e22728a001789b7`.


## 2026-12-29 UTC Update — CI Green (`BranchRT CI` + `HF Kernel Build`), GB10 T5/T6, Stage 1B/1C & T7 Prep

- **GitHub Actions CI (`main` at `8908a7b`):**
  - `HF Kernel Build (branchrt_kv_gather)` run `52488061734` (`upload=false`) **PASSED** end-to-end (`kernel-builder build (upload=false)` in `1m49s`), producing `torch216-cu132-x86_64-linux` and verifying upstream Nix base64 SHA-256 metadata (`integrations/hf_kernels/tests/`: 8/8 tests).
  - `BranchRT CI` (`52486882670` on `b409967`) passed all 6 jobs including `Maturin wheel` (`x86_64-unknown-linux-gnu` & `x86_64-pc-windows-msvc`); run `52488061840` on `8908a7b` covers `8908a7b` cleanly.
- **CUDA Kernels on DGX Spark (`NVIDIA GB10`, `sm_121a`, CUDA 13.0) — Local uncommitted edits synced to Spark:**
  - **K1 (`reports/k1/gb10_k1_g128_clean.json`):** 38/38 parity PASS; `1B_40L_B16_T1_k1_quant_i8` = `2.474 ms / 241.74 GB/s` (`1.022×` vs `torch.compile` `2.528 ms`); `22M_24L_B32_T1_k1_quant_i8` = `2.974 ms / 241.25 GB/s` (`1.032×` vs `torch.compile` `3.068 ms`).
  - **T6 RoPE (`reports/rope/gb10_rope_vec_fair.json`):** 7/7 parity PASS; **`12.001 ms` / `230.11 GB/s`** (`99.2%` of GB10 DRAM triad); **4/4 sanitizers** (`3/3` compact PASS, `0` errors/hazards).
  - **T5 K2 (`reports/k2/gb10_k2_vec_fair_b256.json`):** 11/11 parity PASS; **`10.125 ms` / `252.42 GB/s`** (`14.86×` vs eager `150.481 ms`, **`0.998×`** vs `torch.compile` `10.109 ms`); **4/4 sanitizers** (`6/6` compact PASS, `0` errors/hazards).
  - **T7 H200 / Profiler Diagnosis (`reports/crossarch/calder-h200-diag.md`):** Spark `ncu` blocked by driver `RmProfilingAdminOnly: 1` (`ERR_NVGPUCTRPERM`); `nvcc -Xptxas=-v` confirms `0` register spills (`36–40` regs) on `k_quant_i8_sym_g128_fast`. Cross-arch H200 bottleneck (`681 GB/s` quant vs `2,531–2,572 GB/s` dequant) traced to 8B loads / 4B stores + 5-round warp shuffle + div/mod vs SIMD `vec16`.
- **Stage 1B & 1C (`reports/gate1bc/STATUS.md`, `gb10_{jepa,cosmos3}_selftest.json`):** CPU contract/isolation tests (`12/12` local + `12/12` Spark) and both `--self-test` scripts pass. **T8 real-checkpoint rollout is green:** `reports/stage1b/gb10_jepa_real_rollout.json` verifies exact `176`-tensor / `228,835,328`-param checkpoint structure, FP32/BF16 repeatability, identical-action bitwise equality, and BF16/FP32 top-1 plus full top-3 elite-set agreement. **T9 real-checkpoint load/patch validation is green:** `reports/stage1c/gb10_cosmos3_real_probe_diffusers044_overlay.json` verifies Cosmos3-Edge `28/28` patched layers, exact `549/549` checkpoint/model key coverage, `0` meta tensors, and `semantic_checkpoint_validation_complete = true` under a repeatable non-mutating diffusers `0.44.0` overlay. The older diffusers runtime remains archived as a partial-coverage negative control; this does not yet claim end-to-end generation quality or full 36-layer Cosmos3-Nano runtime loading.
- **Pending cluster re-runs:** Aire L40S (`10267615`) and Calder H200 (`1427560`) hold pre-T5/T6 baselines and await explicit Duo login + Slurm submission authorization; Isambard GH200 remains blocked until `2027-01-05`.
