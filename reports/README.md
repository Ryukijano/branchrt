# BranchRT reports layout

This directory is the evidence index for execution. Do not overwrite or delete existing files. New stage outputs use these conventions:

| Path | Owner / scope |
|---|---|
| `STAGE0_PREFLIGHT.json` | backups, skills, Spark/HF preflight |
| `SKILLS_TRANSFER.{json,md}` | 21 global + 3 project-local skill copies |
| `K1_V011_GB10.md` | K1 v0.1.1 CUDA/parity/sanitizer update |
| `reports/k1/` | ongoing K1 Rust/HF implementation worker |
| `ROPE_KV_GB10.md` / `rope_kv_gb10.json` | fused axial RoPE + KV append GB10 evidence |
| `reports/rope/` | ongoing axial RoPE Rust/HF worker |
| `reports/k2/` | K2 `traj_risk_reduce` worker |
| `reports/arena/` | `branchrt-arena` worker |
| `reports/sched/` | `branchrt-sched` worker |
| `reports/mcp/` | `branchrt-mcp` worker |
| `MASTER_EXECUTION_STATUS.{md,json}` | consolidated stage ledger |
| `../BRANCHRT_WRITEUP.md` | narrative engineering write-up of the whole execution |

Every measured number must come from a JSON artifact or a raw log linked here. Unmeasured cross-architecture or real-checkpoint work is `blocked`, never inferred.

## Remote execution organization

DGX Spark canonical mirror: `~/projects/branchrt/`.
Per-worker temporary files must stay inside the corresponding project/package directory. Large raw logs belong beside the package under `reports/logs/` and then are copied into this index. Slurm job scripts and outputs belong under `integrations/cluster/` or `integrations/isambard/`, not at repository root.
