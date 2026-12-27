#!/bin/bash
# BranchRT real-checkpoint invariance on Isambard-AI Phase 2 (aarch64 GH200).
# Login nodes have NO GPUs — this must run inside a Slurm job (partition
# workq, project u6xn). No downloads inside jobs. Do NOT mix x86
# Calder/Aire containers, wheels, or Slurm flags with this file.
# Submit manually once Clifton auth is confirmed live:
#   ssh -o BatchMode=yes u6xn.aip2.isambard hostname   # must answer
#   ssh -o BatchMode=yes u6xn.aip2.isambard "cd /projects/u6xn/<tree> && sbatch integrations/isambard/robojepa_invariance.sbatch"
#SBATCH --job-name=branchrt-inv-22m
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/branchrt-inv-%j.out
#SBATCH --error=logs/branchrt-inv-%j.err

set -euo pipefail
mkdir -p logs results

SIF=/projects/u6xn/sif-images/pytorch_26.09-py3.sif
# Repo root on Isambard containing integrations/ (staged, not downloaded).
BRANCHRT_HOME="${BRANCHRT_HOME:-/projects/u6xn/branchrt}"
# Read-only research repo paths on Isambard (set at submit time if different).
REPO_MODULES="${REPO_MODULES:-/projects/u6xn/robojepa/modules.py}"
REPO_WM="${REPO_WM:-/projects/u6xn/robojepa/world_model.py}"
CKPT="${CKPT:-/projects/u6xn/rankability/ckpt/wm-22m/cooldown_22m_150k.pth.tar}"
MODEL_HOOK="${MODEL_HOOK:-/projects/u6xn/branchrt/integrations/isambard/model_hook.py:load_wm}"

export TRITON_LIBCUDA_PATH=/.singularity.d/libs   # torch.compile/Inductor
export TMPDIR=/tmp                                # Warp

PY="/projects/u6xn/branchrt/venv/bin/python3"
[ -x "$PY" ] || PY=python3

echo "== host =="; hostname; nvidia-smi --query-gpu=name --format=csv,noheader || true

# 1) Function-level parity of the patched symbols against this repo's files.
apptainer exec --nv --bind /projects/u6xn:/projects/u6xn "$SIF" "$PY" \
  "$BRANCHRT_HOME/integrations/robojepa/run_invariance.py" \
    --mode parity \
    --modules-file "$REPO_MODULES" \
    --world-model-file "$REPO_WM" \
    --out results/invariance_parity_22m.json

# 2) Real-checkpoint rollout invariance (shimmed vs unshimmed predict).
apptainer exec --nv --bind /projects/u6xn:/projects/u6xn "$SIF" "$PY" \
  "$BRANCHRT_HOME/integrations/robojepa/run_invariance.py" \
    --mode rollout \
    --modules-file "$REPO_MODULES" \
    --world-model-file "$REPO_WM" \
    --checkpoint "$CKPT" \
    --model-hook "$MODEL_HOOK" \
    --out results/invariance_rollout_22m.json

echo "== done =="
