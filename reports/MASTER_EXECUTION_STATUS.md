# BranchRT master execution status

Updated: 2026-12-29 (synced to `reports/verification/AUDIT_2026-12-28.md` and verified `main` at `f293f92`)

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


## 2026-12-29 UTC Update — CI Green (`BranchRT CI` + `HF Kernel Build`), GB10 T5/T6, Stage 1B/1C & Remediation Status Addendum

- **GitHub Actions CI (`main` at `f293f92`):**
  - `BranchRT CI` run `52528844240` (`f293f92`): **PASSED** (Rust workspace Linux+Windows, Python 3.10 & 3.12 packaging/tests, Maturin Linux & Windows wheels with `0` skipped tests).
  - `HF Kernel Build (branchrt_kv_gather)` run `52488061734` (`8908a7b`, `upload=false`): **PASSED** (`1m57s`, `torch216-cu132-x86_64-linux`, upstream base64 metadata verified).
- **Workspace Test Count:** **96 Rust tests passing** across `branchrt-arena`, `branchrt-core`, `branchrt-cuda-sys`, `branchrt-mcp`, `branchrt-py`, `branchrt-sched` (replaces stale `63 tests passing`).
- **CUDA Kernels on DGX Spark (`NVIDIA GB10`, `sm_121a`, CUDA 13.0) — Post-T5/T6 Verified Numbers:**
  - **K1 clean (`reports/k1/gb10_k1_g128_clean.json`):** 38/38 parity PASS; `1B_40L_B16_T1_k1_quant_i8` = `2.474 ms / 241.74 GB/s` (`1.022×` vs `torch.compile` `2.528 ms`); `22M_24L_B32_T1_k1_quant_i8` = `2.974 ms / 241.25 GB/s` (`1.032×` vs `torch.compile` `3.068 ms`).
  - **Axial RoPE+KV (`reports/rope/gb10_rope_vec_fair.json`):** 7/7 parity PASS; **`12.001 ms` / `230.11 GB/s`** (~99.2% of GB10 `231.9 GB/s` DRAM triad); **4/4 sanitizers** (`3/3` compact PASS, `0` errors/hazards).
  - **K2 (`reports/k2/gb10_k2_vec_fair_b256.json`):** 11/11 parity PASS; **`10.125 ms` / `252.42 GB/s`** (`14.86×` vs eager `150.481 ms`, **`0.998×`** vs `torch.compile` `10.109 ms`); **4/4 sanitizers** (`6/6` compact PASS, `0` errors/hazards).
- **Stage 1B & 1C Real-Checkpoint Status (`reports/gate1bc/STATUS.md`, `reports/stage1b/gb10_jepa_real_rollout.json`, `reports/stage1c/gb10_cosmos3_real_probe_diffusers044_overlay.json`):**
  - Stage 1B (`jepa_wm_droid`): exact `176` tensors / `228,835,328` params, deterministic FP32/BF16, identical-action bitwise equality, BF16/FP32 top-1 & top-3 elite-set agreement (`[2, 0, 1]`).
  - Stage 1C (`Cosmos3-Edge`): `28/28` patched layers, `549/549` keys, `0` meta tensors via repeatable 42-package diffusers `0.44.0` overlay (`semantic_checkpoint_validation_complete = true`). Not yet claiming generation quality or full 36-layer `Cosmos3-Nano` runtime load.
- **Remediated Rust Runtime Items (`main` at `f293f92`):**
  - F1 (K2 fair `fp16` baseline), F2 (`DLPACK_FLAG_BITMASK_READ_ONLY = 0x01`, `kDLBool = (6, 8, 1)`), F3 (CoW refcount table), F5 (hoisted RoPE pointer tables), F10a–e (`DLManagedTensorVersioned` C-ABI in `branchrt-cuda-sys`, async `begin_release_staging`/`reclaim_staging_ready`, D2D `copy_device_to_device`, `Slab::prune_complete`, parameterized `ReclaimHook`), and F11 (dead code/warning cleanup) are resolved on `main` (`f293f92`).
  - Still open honestly: Aire L40S & Calder H200 post-T5/T6 Slurm re-runs (require Duo login); Calder H200 `Python.h` + `racecheck`/`initcheck`/`synccheck` + `ncu` counters; Isambard GH200 suspended until `2027-01-05`; `branchrt-py` callback engine / PyCapsule runtime wiring (in progress separately).
