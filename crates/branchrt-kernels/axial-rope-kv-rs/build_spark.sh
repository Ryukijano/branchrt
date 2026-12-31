#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NVCC="/usr/local/cuda-13.0/bin/nvcc"
ARCH="${ARCH:-sm_121a}"
mkdir -p "${SCRIPT_DIR}/build"
"${NVCC}" -arch="${ARCH}" -O3 -lineinfo -std=c++17 -shared -Xcompiler -fPIC \
  -DBRANCHRT_TARGET_ARCH=\"${ARCH}\" \
  "${SCRIPT_DIR}/cuda/axial_rope_kv.cu" -o "${SCRIPT_DIR}/build/libaxial_rope_kv.so"
ls -lh "${SCRIPT_DIR}/build/libaxial_rope_kv.so"
