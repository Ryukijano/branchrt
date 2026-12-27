# integrations/cluster — Calder / Aire staging

Scripts only. Nothing here submits jobs; a human submits after login.

| Script | Cluster | GPU | Purpose |
|---|---|---|---|
| `calder_kernel_validate.sbatch` | Calder | H200 NVL (x86) | synthetic shim/kernel parity (`verify_invariance.py`) |
| `aire_kernel_validate.sbatch` | Aire | L40S (x86) | same, on Aire |

Rules baked into both scripts:

- `--nodes=1 --gpus=1 --time=00:30:00` (bounded validation, per policy).
- **No downloads inside jobs.** Rsync `integrations/` + `bench/` to
  `$CALDER_SCRATCH/branchrt` / `$AIRE_SCRATCH/branchrt` before submitting.
- No architecture mixing: Calder/Aire are x86; the Isambard SIF
  (`pytorch_26.09-py3.sif`, aarch64) must never be used here, and these
  scripts must not run on Isambard.

Before submitting:

```bash
cd /d/Projects/world_models_interpra   # repo that owns cluster scripts
bash cluster/status.sh                 # both must be UP, else human Duo login
source cluster/env.sh
rsync -a --exclude __pycache__ /d/Projects/branchrt/integrations \
       /d/Projects/branchrt/bench "$CALDER_HOST:$CALDER_SCRATCH/branchrt/"
ssh -o BatchMode=yes "$CALDER_HOST" "cd $CALDER_SCRATCH/branchrt && sbatch integrations/cluster/calder_kernel_validate.sbatch"
```

Status at authoring time (read-only probe): **Calder DOWN, Aire DOWN** —
both need a human Duo login via `bash cluster/login_window.sh`.
