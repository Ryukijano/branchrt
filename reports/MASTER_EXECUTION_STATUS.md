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
