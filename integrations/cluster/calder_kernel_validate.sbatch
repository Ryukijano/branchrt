#!/bin/bash
# BranchRT CUDA kernel validation on Calder H200 (x86, sm_90).
#SBATCH --job-name=branchrt-kval-calder
#SBATCH --partition=calder-gpu-hopper
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/branchrt-kval-calder-%j.out
#SBATCH --error=logs/branchrt-kval-calder-%j.err

set -euo pipefail
mkdir -p logs results

# No downloads inside jobs: BranchRT must already be staged here.
BRANCHRT_HOME="${BRANCHRT_HOME:-/scratch-calder/users/kcwp264/branchrt}"
cd "$BRANCHRT_HOME"

module load calder/hopper cuda/13.3.0
bash integrations/cluster/cuda_validate.sh sm_90 python3 calder-h200 memcheck
