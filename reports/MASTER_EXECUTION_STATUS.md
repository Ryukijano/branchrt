# BranchRT master execution status

Updated: 2026-12-26 17:58 UTC

| Stage | Status | Evidence |
|---|---|---|
| 0. Backups, skills, preflight | **DONE_WITH_CONCERNS** | `STAGE0_PREFLIGHT.json`, `SKILLS_TRANSFER.md`; HF/Nix absent. |
| 1. K1 v0.1.1 | **DONE_WITH_CONCERNS** | `reports/k1/STATUS.md`; CUDA 38/38 + sanitizers clean; Rust selftest/sanitizers clean; HF scaffold unevaluated. |
| 2. Axial RoPE/KV | **DONE_WITH_CONCERNS** | `reports/rope/STATUS.md`; CUDA 7/7 + sanitizers clean; cuda-oxide 8/8; HF scaffold unevaluated. |
| 3. K2 Mode A | **DONE_WITH_CONCERNS** | `reports/k2/STATUS.md`; CUDA 11/11, 9.99x, sanitizers clean; cutile blocked on CUDA/tileiras >=13.2. |
| 4. Cross-arch + HF Hub | **DONE_WITH_CONCERNS** | `reports/crossarch/CROSSARCH_STATUS.md`: Aire L40S validation completed green; Calder H200 job 1376449 pending; Isambard closed until 2027-01-05; HF/Nix absent. |
| 5. v0.2 arena/sched/PyO3 | **DONE** | `reports/workspace_final_checks_spark.log`: workspace tests, clippy, fmt, PyO3 feature check pass on Spark. |
| 6. v0.3 adapters + MCP schema | **DONE_WITH_CONCERNS** | `reports/mcp/STATUS.md`, `reports/adapters/STATUS.md`; schema/adapters/staging done, networked transports and real GeoSurg absent. |
| 7. Repro bundle | **DONE** | `reports/FINAL_EXECUTION_REPORT.md`, `reports/reproducibility_manifest.json`, `reports/SHA256SUMS.txt`, `reports/backup_latest.json`. |

Final local backup metadata: see `reports/backup_latest.json`.

Final Spark backup: `/home/aimsgroupuol/backups/branchrt-exec-final.tar.gz` SHA256 `2e814d1afd7226bdd23a8d8c77e7e6ceef23b2e1abc5153a0e22728a001789b7`.
