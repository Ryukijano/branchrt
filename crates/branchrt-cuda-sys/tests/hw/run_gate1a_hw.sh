#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/local/cuda-13.0/bin:$HOME/.cargo/bin:$PATH"
ROOT="$HOME/projects/branchrt"
CRATE="$ROOT/crates/branchrt-cuda-sys"
ARENA="$ROOT/crates/branchrt-arena"
BUILD="$CRATE/build_hw"
OUT="$ROOT/reports/gate1a"
LOGS="$OUT/logs"
PY="$HOME/aimsenv/bin/python"
NVCC="/usr/local/cuda-13.0/bin/nvcc"
CS="/usr/local/cuda-13.0/bin/compute-sanitizer"
TORCH_INC="$($PY -c 'import torch.utils.cpp_extension as e; print(e.include_paths()[0])')"

mkdir -p "$BUILD" "$LOGS"

echo "=== Preflight MemAvailable check ==="
MEM_AVAIL_KB="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
echo "MemAvailable_before_kB=$MEM_AVAIL_KB" | tee "$LOGS/mem_preflight.log"
if (( MEM_AVAIL_KB < 25 * 1024 * 1024 )); then
    echo "ABORT: MemAvailable < 25 GiB" >&2
    exit 1
fi

echo "=== 1. branchrt-arena tests (default + --features cuda) ==="
(cd "$ARENA" && cargo test --offline) | tee "$LOGS/arena_test_default.log"
(cd "$ARENA" && cargo test --offline --features cuda) | tee "$LOGS/arena_test_cuda_flag.log"
(cd "$ARENA" && cargo clippy --offline --all-targets -- -D warnings) | tee "$LOGS/arena_clippy.log"
(cd "$ARENA" && cargo clippy --offline --all-targets --features cuda -- -D warnings) | tee "$LOGS/arena_clippy_cuda_flag.log"

echo "=== 2. branchrt-cuda-sys tests & clippy (stub + --features cuda) ==="
(cd "$CRATE" && cargo test --offline) | tee "$LOGS/cuda_sys_test_stub.log"
(cd "$CRATE" && cargo test --offline --features cuda -- --nocapture) | tee "$LOGS/cuda_sys_test_cuda.log"
(cd "$CRATE" && cargo clippy --offline --all-targets --features cuda -- -D warnings) | tee "$LOGS/cuda_sys_clippy.log"
(cd "$CRATE" && cargo build --offline --features cuda) | tee "$LOGS/cuda_sys_build.log"

echo "=== 3. Compile Rust cdylib bridge & CUDA sm_121a test binaries ==="
RLIB="$(ls -t "$CRATE"/target/debug/deps/libbranchrt_cuda_sys-*.rlib | head -n 1)"
SHIM_DIR="$(dirname "$(find "$CRATE/target/debug/build" -name 'libbranchrt_cuda_shim.a' | head -n 1)")"
rustc --edition 2021 --crate-type cdylib -O \
    "$CRATE/tests/hw/dlpack_bridge.rs" \
    --extern "branchrt_cuda_sys=$RLIB" \
    -L "dependency=$CRATE/target/debug/deps" \
    -L "native=$SHIM_DIR" \
    -L "native=/usr/local/cuda-13.0/lib64" \
    -L "native=/lib/aarch64-linux-gnu" \
    -l static=branchrt_cuda_shim \
    -l dylib=cudart \
    -l dylib=cuda \
    -C link-arg=-Wl,-rpath,/usr/local/cuda-13.0/lib64 \
    -o "$BUILD/libbrt_dlpack_bridge.so"

"$NVCC" -arch=sm_121a -O2 -std=c++17 -lineinfo \
    "$CRATE/tests/hw/mem_accounting.cu" \
    -L/usr/local/cuda-13.0/lib64 -L/lib/aarch64-linux-gnu -lcuda -lcudart \
    -Xlinker -rpath,/usr/local/cuda-13.0/lib64 \
    -o "$BUILD/mem_accounting"

"$NVCC" -arch=sm_121a -O2 -std=c++17 -lineinfo -shared -Xcompiler -fPIC \
    -I"$TORCH_INC" \
    "$CRATE/tests/hw/dlpack_stream_test.cu" \
    -L/usr/local/cuda-13.0/lib64 -lcudart \
    -Xlinker -rpath,/usr/local/cuda-13.0/lib64 \
    -o "$BUILD/libbrt_dlpack_test.so"

echo "=== 4. GB10 memory accounting experiments (isolated subprocesses) ==="
"$BUILD/mem_accounting" --mode=malloc --mb=256 > "$LOGS/mem_malloc_256.json"
"$BUILD/mem_accounting" --mode=malloc --mb=512 > "$LOGS/mem_malloc_512.json"
"$BUILD/mem_accounting" --mode=managed --mb=256 > "$LOGS/mem_managed_256.json"
"$BUILD/mem_accounting" --mode=managed --mb=512 > "$LOGS/mem_managed_512.json"
"$BUILD/mem_accounting" --mode=managed --mb=512 --read-mostly > "$LOGS/mem_managed_512_rm.json"
"$BUILD/mem_accounting" --mode=vmm --mb=256 > "$LOGS/mem_vmm_256.json"
"$BUILD/mem_accounting" --mode=vmm --mb=512 > "$LOGS/mem_vmm_512.json"

echo "=== 5. Real DLPack 1.x stream-ordered handoff & PyTorch test ==="
"$PY" "$CRATE/tests/hw/dlpack_pytorch_test.py" \
    --bridge-so "$BUILD/libbrt_dlpack_bridge.so" \
    --test-so "$BUILD/libbrt_dlpack_test.so" \
    --out-json "$LOGS/dlpack_pytorch.json" | tee "$LOGS/dlpack_pytorch.log"

echo "=== 6. compute-sanitizer suite (--target-processes all --error-exitcode 1) ==="
"$CS" --tool memcheck --padding 256 --target-processes all --error-exitcode 1 \
    "$PY" "$CRATE/tests/hw/dlpack_pytorch_test.py" \
    --bridge-so "$BUILD/libbrt_dlpack_bridge.so" \
    --test-so "$BUILD/libbrt_dlpack_test.so" \
    --sanitizer \
    --out-json "$LOGS/dlpack_memcheck.json" > "$LOGS/dlpack_memcheck.log" 2>&1
echo "memcheck rc=$?"

for tool in racecheck initcheck synccheck; do
    "$CS" --tool "$tool" --target-processes all --error-exitcode 1 \
        "$PY" "$CRATE/tests/hw/dlpack_pytorch_test.py" \
        --bridge-so "$BUILD/libbrt_dlpack_bridge.so" \
        --test-so "$BUILD/libbrt_dlpack_test.so" \
        --sanitizer \
        --out-json "$LOGS/dlpack_${tool}.json" > "$LOGS/dlpack_${tool}.log" 2>&1
    echo "$tool rc=$?"
done

# Also memcheck the newest Rust crate hardware tests binary (`--features cuda` build)!
TEST_BIN="$(ls -t "$CRATE"/target/debug/deps/cuda_sys_tests-* | grep -v '\.d$' | head -n 1)"
echo "Memchecking Rust test binary: $TEST_BIN"
"$CS" --tool memcheck --padding 256 --target-processes all --error-exitcode 1 \
    "$TEST_BIN" --test-threads=1 > "$LOGS/rust_tests_memcheck.log" 2>&1
echo "rust_tests_memcheck rc=$?"

MEM_AVAIL_AFTER_KB="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
echo "MemAvailable_after_kB=$MEM_AVAIL_AFTER_KB" | tee -a "$LOGS/mem_preflight.log"
echo "=== DONE GATE 1A HW RUN ==="
