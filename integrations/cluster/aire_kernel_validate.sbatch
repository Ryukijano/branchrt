#!/bin/bash
# BranchRT CUDA kernel validation on Aire L40S (x86, sm_89).
#SBATCH --job-name=branchrt-kval-aire
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/branchrt-kval-aire-%j.out
#SBATCH --error=logs/branchrt-kval-aire-%j.err

set -euo pipefail
mkdir -p logs results

# No downloads inside jobs: BranchRT must already be staged here.
BRANCHRT_HOME="${BRANCHRT_HOME:-/scratch/kcwp264/branchrt}"
cd "$BRANCHRT_HOME"

module load cuda/12.6.2
PYTHON=/scratch/kcwp264/conda/envs/endofm-lv/bin/python
bash integrations/cluster/cuda_validate.sh sm_89 "$PYTHON" aire-l40s memcheck
