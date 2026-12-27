# BranchRT external-adapter status — disjoint slice

Date: 2026-12 (authoring session). Editable scope honored: only
`integrations/**` and `reports/adapters/**` were touched. Research repos
(`world_models_interpra`, `isambard/lewm`, `geosurg_miccai2027`) are
read-only and were not modified. No GPU/benchmark workloads ran locally;
lightweight checks ran on `spark-1240-tailscale` only.

## Files created

| File | Role |
|---|---|
| `integrations/robojepa/manifest.json` | state/action/dtype/snapshot/host-sync contract |
| `integrations/robojepa/run_invariance.py` | real-checkpoint runner interface (`--mode parity` / `--mode rollout`), repo paths passed explicitly — no repo edits |
| `integrations/lewm/manifest.json` | PushT contract + identity guard spec |
| `integrations/lewm/pusht_adapter.py` | inspect-before-run guard; refuses non-PushT configs |
| `integrations/geosurg/manifest.json` | synthetic-only contract (no runnable artifact exists) |
| `integrations/geosurg/prefix_replay_fallback.py` | `PrefixReplayFallback` deterministic replay + `--self-check` |
| `integrations/cluster/{calder,aire}_kernel_validate.sbatch`, `README.md` | 1n/1g/30min kernel-validation staging, x86 only |
| `integrations/isambard/robojepa_invariance.sbatch`, `model_hook.py`, `README.md` | real 22M invariance staging, aarch64 GH200 only |

Pre-existing `integrations/robojepa/{cached_rope_pose.py,shim.py,verify_invariance.py}`
were left untouched (they already pass synthetic parity).

## Synthetic vs real

- **Synthetic & verified (on spark):** all five Python files compile
  (`py_compile`); `pusht_adapter.py` accepts the real PushT config
  (`data_pusht/checkpoints/pusht/lewm/config.json`, `_target_=LeWM`,
  `action_encoder.input_dim=10`) and **refuses** the DROID config
  (`runs/checkpoints/lewm/config.json`, `input_dim=35`, `_target_=jepa.JEPA`);
  `PrefixReplayFallback.self_check()` passes (deterministic, seed-sensitive,
  `disagree_self≈0`).
- **Synthetic & previously verified (local GPU, earlier session):**
  `verify_invariance.py` parity of `CachedRotate1D` / `pose_update_gpu`.
- **Real, blocked:** RoboJEPA 22M/1B checkpoint invariance
  (`run_invariance.py --mode rollout`) — needs Isambard Clifton auth and a
  filled `model_hook.load_wm`.
- **Real, blocked:** LeWM PushT `.load()` — guard passes; weight load +
  rollout deferred to a cluster job (`weights.pt` exists in repo).
- **Not runnable:** GeoSurg has no checkpoint/env/eval entry — only the
  labeled synthetic contract exists. This is a property of the repo, not a
  temporary blocker.

## Cluster auth status (read-only probes this session)

| Target | Probe | Result |
|---|---|---|
| spark-1240-tailscale | `ssh -o BatchMode=yes spark-1240-tailscale hostname` | **UP** (`spark-1240`); system `python3` lacks numpy, use `~/miniconda3/bin/python` |
| Calder | `bash cluster/status.sh` | **DOWN** — no live master; human Duo via `bash cluster/login_window.sh` |
| Aire | `bash cluster/status.sh` | **DOWN** — same |
| Isambard `u6xn.aip2.isambard` | `ssh -o BatchMode=yes -o ConnectTimeout=10` | **TIMEOUT** at banner exchange — Clifton login likely expired; human must refresh |

No interactive Duo was initiated and no credentials were touched.

## How to run each job after login

1. **Calder/Aire kernel validation:**
   `bash cluster/status.sh` (in `world_models_interpra`) → rsync
   `integrations/`+`bench/` to `$CALDER_SCRATCH/branchrt` (or Aire) →
   `ssh -o BatchMode=yes "$CALDER_HOST" "cd $CALDER_SCRATCH/branchrt && sbatch integrations/cluster/calder_kernel_validate.sbatch"`.
   See `integrations/cluster/README.md`.
2. **Isambard real invariance:** verify
   `ssh -o BatchMode=yes u6xn.aip2.isambard hostname` answers → rsync
   `integrations/` to `/projects/u6xn/branchrt/` → implement
   `integrations/isambard/model_hook.py::load_wm` →
   `sbatch integrations/isambard/robojepa_invariance.sbatch`. Env overrides:
   `REPO_MODULES`, `REPO_WM`, `CKPT`, `MODEL_HOOK`.
3. **LeWM PushT guard (no GPU):** `python3 integrations/lewm/pusht_adapter.py
   <checkpoint_dir>` — exits 0 only for true PushT identity.
4. **GeoSurg synthetic:** `python3 integrations/geosurg/prefix_replay_fallback.py`.
