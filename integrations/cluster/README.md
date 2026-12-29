# integrations/cluster — Calder / Aire staging

Scripts only. Nothing here submits jobs; a human submits after login.

| Script | Cluster | GPU | Purpose |
|---|---|---|---|
| `calder_kernel_validate.sbatch` | Calder | H200 NVL (x86) | build the current K1/RoPE/K2 CUDA fallback kernels, run parity + benchmarks, then compact `memcheck` validation |
| `aire_kernel_validate.sbatch` | Aire | L40S (x86) | same, on Aire |
| `aire_k1_full_sanitizers.sbatch` | Aire | L40S (x86) | bounded K1 four-tool sanitizer sweep |

Rules baked into the validation scripts:

- `--nodes=1 --gpus=1 --time=00:30:00` (bounded validation, per policy).
- **No downloads inside jobs.** Stage `crates/branchrt-kernels/` and
  `integrations/cluster/` under `$CALDER_SCRATCH/branchrt` or
  `$AIRE_SCRATCH/branchrt` before submitting. The kernel harnesses compile and
  execute files below `crates/branchrt-kernels/`; staging only `integrations/`
  and `bench/` is insufficient.
- No architecture mixing: Calder/Aire are x86; the Isambard SIF
  (`pytorch_26.09-py3.sif`, aarch64) must never be used here, and these
  scripts must not run on Isambard.

Prepare only after login is live; do not submit without explicit approval:

```bash
cd /d/Projects/world_models_interpra   # repo that owns cluster scripts
bash cluster/status.sh                 # both must be UP, else human Duo login
source cluster/env.sh

cd /d/Projects/branchrt
tar czf - --exclude='__pycache__' --exclude='build' \
  crates/branchrt-kernels integrations/cluster | \
  ssh -o BatchMode=yes "$CALDER_HOST" \
    "mkdir -p '$CALDER_SCRATCH/branchrt' && tar xzf - -C '$CALDER_SCRATCH/branchrt'"
ssh -o BatchMode=yes "$CALDER_HOST" \
  "cd '$CALDER_SCRATCH/branchrt' && sbatch integrations/cluster/calder_kernel_validate.sbatch"
```

For Aire, repeat the same staging command with `$AIRE_HOST`/`$AIRE_SCRATCH`,
then submit `integrations/cluster/aire_kernel_validate.sbatch` only after
explicit approval.

Status at last read-only probe (2026-12-29): **Calder DOWN, Aire DOWN** —
both need a human Duo login via `bash cluster/login_window.sh`.
