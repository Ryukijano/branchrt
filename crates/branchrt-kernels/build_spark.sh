#!/usr/bin/env bash
set -euo pipefail

# Build BranchRT K1 (kv_slot_gather_scatter) CUDA C++ fallback + optional cuda-oxide crate on DGX Spark.
# Always invokes /usr/local/cuda-13.0/bin explicitly (verified Spark PATH caveat) and sources ~/.cargo/env.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NVCC="/usr/local/cuda-13.0/bin/nvcc"
ARCH="${ARCH:-sm_121a}"
OUT_DIR="${SCRIPT_DIR}/build"
mkdir -p "${OUT_DIR}"

echo "=== Toolchain Check ==="
"${NVCC}" --version
[ -f "${HOME}/.cargo/env" ] && . "${HOME}/.cargo/env"
cargo-oxide --version || echo "WARN: cargo-oxide not found"

echo "=== Building CUDA C++ fallback (.so with -O3 -lineinfo) ==="
"${NVCC}" \
    -arch="${ARCH}" \
    -O3 \
    -lineinfo \
    -std=c++17 \
    -shared \
    -Xcompiler -fPIC \
    "${SCRIPT_DIR}/cuda/kv_gather_scatter.cu" \
    -o "${OUT_DIR}/libkv_gather_scatter.so"
ls -lh "${OUT_DIR}/libkv_gather_scatter.so"

if [[ "${BUILD_OXIDE:-1}" == "1" ]] && [[ -d "${SCRIPT_DIR}/kv-gather-rs" ]]; then
    echo "=== Building cuda-oxide 0.2.1 Rust crate (kv-gather-rs) ==="
    (
        cd "${SCRIPT_DIR}/kv-gather-rs"
        cargo oxide build --arch "${ARCH}" --lineinfo 2>&1
    )
fi

echo "=== Build Complete ==="
