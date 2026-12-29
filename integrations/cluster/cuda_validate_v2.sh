#!/bin/bash
# Build, profile, benchmark, and 4-tool sanitize BranchRT CUDA kernels.
# Arguments: <sm_arch> <python_executable> <cluster_label> [run_ncu:0|1]
set -euo pipefail

ARCH="${1:?sm arch required, e.g. sm_90 or sm_89}"
PYTHON="${2:?python executable required}"
LABEL="${3:?cluster label required}"
RUN_NCU="${4:-0}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

OUT_DIR="results/crossarch/${LABEL}"
LOG_DIR="logs/${LABEL}"
mkdir -p "$OUT_DIR" "$LOG_DIR" \
  crates/branchrt-kernels/build \
  crates/branchrt-kernels/axial-rope-kv-rs/build \
  crates/branchrt-kernels/traj-risk-rs/build

echo "== environment =="
hostname
date -u +%Y-%m-%dT%H:%M:%SZ
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader || true
command -v nvcc
nvcc --version | tail -n 4
"$PYTHON" - <<'PY'
import os, sys, sysconfig, torch
inc = sysconfig.get_path("include")
print("python:", sys.version.split()[0], "Python.h:", os.path.exists(os.path.join(inc, "Python.h")), inc)
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0), "capability:", torch.cuda.get_device_capability(0))
PY

echo "== build sm arch ${ARCH} (-Xptxas=-v) =="
nvcc -arch="${ARCH}" -O3 -lineinfo -Xptxas=-v -std=c++17 -shared -Xcompiler -fPIC \
  crates/branchrt-kernels/cuda/kv_gather_scatter.cu \
  -o crates/branchrt-kernels/build/libkv_gather_scatter.so \
  2>&1 | tee "${LOG_DIR}/${LABEL}_k1_build.log"
nvcc -arch="${ARCH}" -O3 -lineinfo -Xptxas=-v -std=c++17 -shared -Xcompiler -fPIC \
  crates/branchrt-kernels/axial-rope-kv-rs/cuda/axial_rope_kv.cu \
  -o crates/branchrt-kernels/axial-rope-kv-rs/build/libaxial_rope_kv.so \
  2>&1 | tee "${LOG_DIR}/${LABEL}_rope_build.log"
nvcc -arch="${ARCH}" -O3 -lineinfo -Xptxas=-v -std=c++17 -shared -Xcompiler -fPIC \
  crates/branchrt-kernels/traj-risk-rs/cuda/traj_risk_reduce.cu \
  -o crates/branchrt-kernels/traj-risk-rs/build/libtraj_risk_reduce.so \
  2>&1 | tee "${LOG_DIR}/${LABEL}_k2_build.log"

echo "== parity and benchmarks =="
"$PYTHON" crates/branchrt-kernels/verify_k1_spark.py \
  --so crates/branchrt-kernels/build/libkv_gather_scatter.so \
  --bench --out-json "${OUT_DIR}/${LABEL}_k1.json"
"$PYTHON" crates/branchrt-kernels/axial-rope-kv-rs/verify_spark.py \
  --so crates/branchrt-kernels/axial-rope-kv-rs/build/libaxial_rope_kv.so \
  --bench --out-json "${OUT_DIR}/${LABEL}_rope.json"
"$PYTHON" crates/branchrt-kernels/traj-risk-rs/verify_spark.py \
  --so crates/branchrt-kernels/traj-risk-rs/build/libtraj_risk_reduce.so \
  --bench --bench-batch 256 --out-json "${OUT_DIR}/${LABEL}_k2.json"

echo "== 4-tool compute-sanitizer =="
if command -v compute-sanitizer >/dev/null 2>&1; then
  for tool in memcheck racecheck initcheck synccheck; do
    echo "--- K1 ${tool} ---"
    compute-sanitizer --tool "${tool}" --error-exitcode 91 \
      "$PYTHON" crates/branchrt-kernels/verify_k1_spark.py \
      --so crates/branchrt-kernels/build/libkv_gather_scatter.so \
      --sanitizer-only --out-json "${OUT_DIR}/${LABEL}_k1_${tool}.json" \
      >"${LOG_DIR}/${LABEL}_k1_${tool}.log" 2>&1
    echo "PASS K1 ${tool}"

    echo "--- RoPE ${tool} ---"
    compute-sanitizer --tool "${tool}" --error-exitcode 91 \
      "$PYTHON" crates/branchrt-kernels/axial-rope-kv-rs/verify_spark.py \
      --so crates/branchrt-kernels/axial-rope-kv-rs/build/libaxial_rope_kv.so \
      --sanitizer-only --out-json "${OUT_DIR}/${LABEL}_rope_${tool}.json" \
      >"${LOG_DIR}/${LABEL}_rope_${tool}.log" 2>&1
    echo "PASS RoPE ${tool}"

    echo "--- K2 ${tool} ---"
    compute-sanitizer --tool "${tool}" --error-exitcode 91 \
      "$PYTHON" crates/branchrt-kernels/traj-risk-rs/verify_spark.py \
      --so crates/branchrt-kernels/traj-risk-rs/build/libtraj_risk_reduce.so \
      --sanitizer-only --out-json "${OUT_DIR}/${LABEL}_k2_${tool}.json" \
      >"${LOG_DIR}/${LABEL}_k2_${tool}.log" 2>&1
    echo "PASS K2 ${tool}"
  done
else
  echo "compute-sanitizer not found" > "${OUT_DIR}/${LABEL}_sanitizer_missing.txt"
fi

if [ "${RUN_NCU}" = "1" ]; then
  echo "== Nsight Compute (best-effort) =="
  if command -v ncu >/dev/null 2>&1; then
    ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread \
      --kernel-name regex:k_quant_i8_sym_g128_vec16 \
      --launch-skip 3 --launch-count 1 \
      "$PYTHON" crates/branchrt-kernels/verify_k1_spark.py \
      --so crates/branchrt-kernels/build/libkv_gather_scatter.so \
      --bench --out-json "${OUT_DIR}/${LABEL}_k1_ncu_run.json" \
      >"${LOG_DIR}/${LABEL}_k1_ncu.log" 2>&1 || echo "NCU_UNAVAILABLE_OR_PERM_DENIED (see ${LOG_DIR}/${LABEL}_k1_ncu.log)"
  else
    echo "ncu not found" > "${LOG_DIR}/${LABEL}_k1_ncu.log"
  fi
fi

echo "== validation v2 complete =="
