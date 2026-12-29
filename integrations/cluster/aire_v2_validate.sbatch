#!/bin/bash
# BranchRT v2 CUDA kernel validation on Aire L40S (x86, sm_89):
# vectorized RoPE, vectorized K2, uint4+FastDiv32 K1, 4-tool sanitizers.
#SBATCH --job-name=branchrt-kval-aire-v2
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/branchrt-kval-aire-v2-%j.out
#SBATCH --error=logs/branchrt-kval-aire-v2-%j.err

set -euo pipefail
mkdir -p logs results

BRANCHRT_HOME="${BRANCHRT_HOME:-/scratch/kcwp264/branchrt}"
cd "$BRANCHRT_HOME"

module load cuda/12.6.2
PYTHON=/scratch/kcwp264/conda/envs/endofm-lv/bin/python
bash integrations/cluster/cuda_validate_v2.sh sm_89 "$PYTHON" aire-l40s-v2 0
