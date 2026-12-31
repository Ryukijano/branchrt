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
| 6. v0.3 adapters + MCP schema/transport | **DONE_WITH_CONCERNS** | `reports/mcp/STATUS.md`, `reports/adapters/STATUS.md`; schema/adapters/staging plus stdio MCP/CLI executable done. Networked HTTP/gRPC retired/out of scope for this package cycle; real GeoSurg remains upstream-artifact blocked. |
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

## 2026-12-29 Late UTC Update — Spark Real-Checkpoint `WorldEngine(backend="native")` E2E, Aire L40S `v2` (`10299166`), & Calder `1547985`

- **DGX Spark (`NVIDIA GB10`, `sm_121a`, `aarch64`) — `bd953ae` verified:**
  - `cargo test --workspace --offline`: **126/126 passed**.
  - Built release `abi3` wheel (`branchrt-0.1.0-cp39-abi3-manylinux_2_34_aarch64.whl`), `.venv` tests `26 passed, 6 skipped` (no torch in `.venv`), and `cosmos3` venv CUDA DLPack capsule test (`test_dlpack_capsule.py`): **`9/9 passed` (including `test_torch_cuda_capsule_if_available`)**.
  - **K1 `uint4`+`FastDiv32` `vec16` (`reports/k1/gb10_k1_vec16.json`):** `0` spills (`52–54` regs on `sm_121a`), **38/38 parity**, **4/4 `compute-sanitizer` tools passed** (`reports/k1/logs/gb10_k1_vec16_*.log`). *(Host was contended at `112–119 GB/s` vs `~232 GB/s` quiet; relative `22M_24L_B32_T1_k1_quant_i8` = `5.089 ms` vs `torch.compile` `6.288 ms`, `1.24×`.)*
  - **Real `jepa-wm-droid` E2E (`reports/stage1b/gb10_jepa_world_engine_native.json`, `gb10_jepa_native_e2e.json`):** `WorldEngine(..., backend="native")` (`bf16`, 8 branches, horizon 3) passed with `mode="native_callback"`, `zero_leak=True` (full & `chunk_size=3`), `host_copy_bytes=0`, `host_sync_ops=0`, `chunk_invariance_max_abs_diff=7.45e-09`, `top1_match=True` (`2`).
  - **Real `cosmos3-edge-policy-droid` E2E (`reports/stage1c/gb10_cosmos3_world_engine_native.json`, `gb10_cosmos3_native_e2e.json`, `diffusers 0.44.0` overlay):** `WorldEngine(..., backend="native")` (`bf16`, 4 branches, horizon 2) passed with `mode="native_callback"`, `zero_leak=True` (full & `chunk_size=3`), `host_copy_bytes=0`, `host_sync_ops=0`, all 6 roles isolated (`und_text_kv` unchanged, `"Rep"`/`None` preserved), `chunk_invariance_max_abs_diff=3.80e-06`, `top1_match=True` (`2`).
- **Aire L40S `v2` (`10299166`, `sm_89`, `torch 2.11.0+cu126`, `gpu008`, `COMPLETED 0:0`, `1m52s`):**
  - Artifacts: `reports/crossarch/aire-l40s-v2/`. All **3 kernels** passed parity + **`0` spills** + **12/12 `compute-sanitizer` runs** (`memcheck`, `racecheck`, `initcheck`, `synccheck`).
  - **K1 `vec16` (38/38):** `22M_24L_B32_T1_k1_quant_i8` = **`1.014 ms / 707.8 GB/s`** (**`1.045×`** vs `torch.compile` `1.060 ms`); `1B_40L_B16_T1_k1_quant_i8` = `0.878 ms / 681.1 GB/s` (`1.011×`); `1B_40L_B16_T1_k1_dequant_i8` = `0.867 ms / 689.4 GB/s` (`1.059×`); `1B_40L_B32_T1_k1_ptrs_quant_i8` = `1.709 ms / 699.7 GB/s` (`0.991×` parity).
  - **K2 vectorized (`B=256`, fair `fp16`, 11/11):** **`3.498 ms / 730.7 GB/s`** (**`0.982×`** vs `torch.compile` `3.433 ms`, **`14.37×`** vs eager `50.280 ms`), up from `3.820 ms / 0.899×`.
  - **Axial RoPE vectorized (7/7):** **`4.129 ms / 668.9 GB/s`** (slightly slower than prior scalar `4.021 ms / 686.8 GB/s` on `sm_89`, vs faster `230.11 GB/s` on `sm_121a`).
- **Calder H200 `v2` (`1547985`, `sm_90`, `jalapeno-vllm` Py `3.11.17` / `Python.h: True` / `torch 2.14.0+cu130`):** **SUBMITTED — `PENDING (Priority)`** (runs `cuda_validate_v2.sh` with 4-tool sanitizers + best-effort `ncu` on `k_quant_i8_sym_g128_vec16`). SSH multiplex expired after submission; needs fresh Duo login to pull results once completed.
- **Tuned Axial RoPE `v3` (`axial_rope_kv.cu` — fused Q+K `Vec2` + `Pow2Chunks` bitshift + `HasBias`/`HasKOut` templates):**
  - Slashed hot `fp16` Q+K registers **`48 → 24` regs** (100% `sm_89` occupancy, **`0` spills** across all 60 kernels).
  - **RTX 4060 (`sm_89`):** `B=8` scaled bench hit **`0.7137 ms` med / `241.84 GB/s` (`245.00 GB/s` p25 = `94.5–95.7%` of `256 GB/s` peak)**, beating both prior `Vec8` (`0.7363 ms`) and scalar (`0.7183 ms`), **11/11** parity incl. misaligned `+2B`/`+4B` fallbacks.
  - **DGX Spark (`sm_121a`, `reports/rope/gb10_rope_v3.json`):** `0` spills (`24–26` regs), **7/7 parity**, **4/4 `compute-sanitizer` tools passed**. *(Host was heavily contended at `~100 GB/s`, so raw ms is not comparable to quiet GB10 `12.001 ms`.)*
  - **Native adapters `sys.path` fix:** Both `jepa_wm_native_adapter.py` and `cosmos3_native_adapter.py` now preserve an already-importable native `branchrt` wheel instead of shadowing it with `crates/branchrt-py/python` (verified `"native_available": true, "ran": true, "mode": "native_callback"` on Spark).
  - **Aire L40S RoPE `v3` (`10299393`, `sm_89`, `gpu013`, `COMPLETED 0:0`, `23s`):** Artifacts under `reports/crossarch/aire-l40s-rope-v3/`. `0` spills (`20–28` regs), **7/7 parity**, **4/4 `compute-sanitizer` tools passed**, **`4.063 ms` (`4.056 ms` min) / `679.76 GB/s`** (faster than `v2` `Vec8` `4.129 ms / 668.9 GB/s`, within `1.0%` of `10267615` `4.021 ms` at L40S DRAM roofline).
  - **All 3 model classes + Stage 2B conformal CLI complete:** `integrations/vjepa2_ac/conformal_verify_cli.py` (`9/9` tests, real `gb10_jepa_real_rollout.json` check confirming `n=1 -> is_infinite=True`, `top1_flips=0`, `elite_overlap=3`) and `integrations/lewm/pusht_native_adapter.py` (`11 passed, 1 skipped` locally; CUDA `--self-test` `chunk_invariance_max_abs_diff=0.0`).
- **Isambard-AI GH200:** suspended until `2027-01-05`.


## 2026-12-31 UTC Update — Implementation Coverage Closure

- **MCP/CLI transport gap closed locally:** registered the existing tracked `crates/branchrt-mcp/src/bin/branchrt-mcp.rs` source as the `branchrt-mcp` binary and verified on Spark with `cargo test -p branchrt-mcp --offline`: **1+5+7+10 passed, 0 failed**. Direct smoke: `list-tools` emitted 10 tools, `call discover_capabilities {}` returned valid capability JSON, and piped stdio initialize/tools-list returned server `branchrt-mcp 0.1.0` plus 10 tools.
- **Full coverage audit added:** `reports/IMPLEMENTATION_COVERAGE_AUDIT.md` classifies every reconstructed plan item as implemented, implemented-with-concerns, externally blocked, retired/no-go, or held for approval.
- **Schema/provenance closure:** benchmark artifacts use `gatekeeper_provenance_v1` as the explicit Python benchmark schema-of-record with exact self-test validation; control-plane trace/API `Provenance` remains the smaller `branchrt.core.v0.1` contract. GB10 normalization is now explicit in Rust: control-plane `sm_121`, nvcc target `sm_121a`. Dirty-tree metadata is conservative and non-causal, with controlled stamping documented for source snapshots.
- **Final verification:** current local HEAD is `202d2a9fb2bf1f4b0e8fd5c6d7021f1d8a7f3060` (`f293f92` in older CI/report text is historical, not current HEAD). A 78-file Rust/workspace hash manifest matched the Spark copy with `missing=0 mismatched=0`; on that copy `cargo fmt --all -- --check`, `cargo test --workspace --offline`, and `cargo clippy --workspace --all-targets --offline -- -D warnings` all exited 0, with **126/126 tests passing**. Windows-side Python evidence: RoPE `--self-test` PASS and `39/39` reference pytest tests passing. `git diff --check` exits 0.
- **No publication performed.** Hugging Face/PyPI/crates remain held for explicit human approval; Calder H200 and Isambard GH200 remain external access gates.
