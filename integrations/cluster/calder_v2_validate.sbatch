#!/bin/bash
# BranchRT v2 CUDA kernel validation on Calder H200 (x86, sm_90):
# Python.h-enabled torch.compile baselines, vectorized RoPE/K2, uint4+FastDiv32 K1,
# 4-tool sanitizers, and best-effort Nsight Compute on k_quant_i8_sym_g128_vec16.
#SBATCH --job-name=branchrt-kval-calder-v2
#SBATCH --partition=calder-gpu-hopper
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/branchrt-kval-calder-v2-%j.out
#SBATCH --error=logs/branchrt-kval-calder-v2-%j.err

set -euo pipefail
mkdir -p logs results

BRANCHRT_HOME="${BRANCHRT_HOME:-/scratch-calder/users/kcwp264/branchrt}"
cd "$BRANCHRT_HOME"

module load calder/hopper cuda/13.3.0
PYTHON=/scratch-calder/users/kcwp264/conda/envs/jalapeno-vllm/bin/python
bash integrations/cluster/cuda_validate_v2.sh sm_90 "$PYTHON" calder-h200-v2 1
