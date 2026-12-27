# integrations/isambard — real RoboJEPA checkpoint invariance

Scripts only. Nothing is submitted; Clifton auth was **expired/unreachable**
at authoring time (BatchMode SSH timed out at banner exchange).

- `robojepa_invariance.sbatch` — 1 node / 1 GPU / 30 min on `workq`
  (aarch64 GH200). Runs `run_invariance.py --mode parity` then
  `--mode rollout` against `cooldown_22m_150k.pth.tar` inside the pinned
  `pytorch_26.09-py3.sif` with `TRITON_LIBCUDA_PATH`/`TMPDIR` set.
- `model_hook.py` — staging point for the repo-specific checkpoint loader;
  `load_wm` is intentionally unimplemented until run on the cluster.

Before submitting:

1. Human refreshes Clifton login; verify: `ssh -o BatchMode=yes -o
   ConnectTimeout=10 u6xn.aip2.isambard hostname`.
2. Rsync `integrations/` to `/projects/u6xn/branchrt/` on Isambard.
3. Fill `model_hook.load_wm` for the real checkpoint API.
4. `sbatch integrations/isambard/robojepa_invariance.sbatch` (all paths
   overridable via env: `REPO_MODULES`, `REPO_WM`, `CKPT`, `MODEL_HOOK`).
