#!/bin/bash
# Full K1 sanitizer sweep on Aire L40S after kernel-source changes.
#SBATCH --job-name=branchrt-k1san-aire
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/branchrt-k1san-aire-%j.out
#SBATCH --error=logs/branchrt-k1san-aire-%j.err

set -euo pipefail
BRANCHRT_HOME="${BRANCHRT_HOME:-/scratch/kcwp264/branchrt}"
cd "$BRANCHRT_HOME"
mkdir -p logs results/crossarch
module load cuda/12.6.2
PYTHON=/scratch/kcwp264/conda/envs/endofm-lv/bin/python

for tool in memcheck racecheck initcheck synccheck; do
  echo "== ${tool} =="
  compute-sanitizer --tool "$tool" --error-exitcode 91 \
    "$PYTHON" crates/branchrt-kernels/verify_k1_spark.py \
    --so crates/branchrt-kernels/build/libkv_gather_scatter.so \
    --sanitizer-only --out-json "results/crossarch/aire-l40s_k1_${tool}.json" \
    >"logs/aire-l40s_k1_${tool}.log" 2>&1
  echo "pass ${tool}"
done
