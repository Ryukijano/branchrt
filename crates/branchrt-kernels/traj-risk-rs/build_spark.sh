#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NVCC="/usr/local/cuda-13.0/bin/nvcc"
ARCH="${ARCH:-sm_121a}"
mkdir -p "${SCRIPT_DIR}/build" "${SCRIPT_DIR}/reports"
"${NVCC}" -arch="${ARCH}" -O3 -lineinfo -std=c++17 -shared -Xcompiler -fPIC \
  "${SCRIPT_DIR}/cuda/traj_risk_reduce.cu" -o "${SCRIPT_DIR}/build/libtraj_risk_reduce.so"
ls -lh "${SCRIPT_DIR}/build/libtraj_risk_reduce.so"
