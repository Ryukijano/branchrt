#!/bin/bash
# Compile and validate BranchRT CUDA fallback kernels inside a Slurm job.
# Arguments: <sm_arch> <python_executable> <cluster_label> [sanitizer]
set -euo pipefail

ARCH="${1:?sm arch required, e.g. sm_90 or sm_89}"
PYTHON="${2:?python executable required}"
LABEL="${3:?cluster label required}"
SANITIZER="${4:-memcheck}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
mkdir -p results/crossarch logs crates/branchrt-kernels/build \
  crates/branchrt-kernels/axial-rope-kv-rs/build \
  crates/branchrt-kernels/traj-risk-rs/build

echo "== environment =="
hostname
date -u +%Y-%m-%dT%H:%M:%SZ
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader || true
command -v nvcc
nvcc --version | tail -n 4
"$PYTHON" - <<'PY'
import torch
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())
if torch.cuda.is_available():
    print('device', torch.cuda.get_device_name(0), 'capability', torch.cuda.get_device_capability(0))
PY

echo "== build sm arch ${ARCH} =="
nvcc -arch="${ARCH}" -O3 -lineinfo -std=c++17 -shared -Xcompiler -fPIC \
  crates/branchrt-kernels/cuda/kv_gather_scatter.cu \
  -o crates/branchrt-kernels/build/libkv_gather_scatter.so
nvcc -arch="${ARCH}" -O3 -lineinfo -std=c++17 -shared -Xcompiler -fPIC \
  crates/branchrt-kernels/axial-rope-kv-rs/cuda/axial_rope_kv.cu \
  -o crates/branchrt-kernels/axial-rope-kv-rs/build/libaxial_rope_kv.so
nvcc -arch="${ARCH}" -O3 -lineinfo -std=c++17 -shared -Xcompiler -fPIC \
  crates/branchrt-kernels/traj-risk-rs/cuda/traj_risk_reduce.cu \
  -o crates/branchrt-kernels/traj-risk-rs/build/libtraj_risk_reduce.so
ls -lh crates/branchrt-kernels/build/libkv_gather_scatter.so \
  crates/branchrt-kernels/axial-rope-kv-rs/build/libaxial_rope_kv.so \
  crates/branchrt-kernels/traj-risk-rs/build/libtraj_risk_reduce.so

echo "== parity and benchmarks =="
"$PYTHON" crates/branchrt-kernels/verify_k1_spark.py \
  --so crates/branchrt-kernels/build/libkv_gather_scatter.so \
  --bench --out-json "results/crossarch/${LABEL}_k1.json"
"$PYTHON" crates/branchrt-kernels/axial-rope-kv-rs/verify_spark.py \
  --so crates/branchrt-kernels/axial-rope-kv-rs/build/libaxial_rope_kv.so \
  --bench --out-json "results/crossarch/${LABEL}_rope.json"
"$PYTHON" crates/branchrt-kernels/traj-risk-rs/verify_spark.py \
  --so crates/branchrt-kernels/traj-risk-rs/build/libtraj_risk_reduce.so \
  --bench --bench-batch 256 --out-json "results/crossarch/${LABEL}_k2.json"

echo "== compact memory-safety validation (${SANITIZER}) =="
if command -v compute-sanitizer >/dev/null 2>&1; then
  compute-sanitizer --tool "${SANITIZER}" --error-exitcode 91 \
    "$PYTHON" crates/branchrt-kernels/verify_k1_spark.py \
    --so crates/branchrt-kernels/build/libkv_gather_scatter.so \
    --sanitizer-only --out-json "results/crossarch/${LABEL}_k1_memcheck.json" \
    >"logs/${LABEL}_k1_memcheck.log" 2>&1
  compute-sanitizer --tool "${SANITIZER}" --error-exitcode 91 \
    "$PYTHON" crates/branchrt-kernels/axial-rope-kv-rs/verify_spark.py \
    --so crates/branchrt-kernels/axial-rope-kv-rs/build/libaxial_rope_kv.so \
    --sanitizer-only --out-json "results/crossarch/${LABEL}_rope_memcheck.json" \
    >"logs/${LABEL}_rope_memcheck.log" 2>&1
  compute-sanitizer --tool "${SANITIZER}" --error-exitcode 91 \
    "$PYTHON" crates/branchrt-kernels/traj-risk-rs/verify_spark.py \
    --so crates/branchrt-kernels/traj-risk-rs/build/libtraj_risk_reduce.so \
    --sanitizer-only --out-json "results/crossarch/${LABEL}_k2_memcheck.json" \
    >"logs/${LABEL}_k2_memcheck.log" 2>&1
  echo "sanitizer_pass=${SANITIZER}"
else
  echo "compute-sanitizer not found" > "results/crossarch/${LABEL}_sanitizer_missing.txt"
fi

echo "== validation complete =="
