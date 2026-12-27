# Benchmark scaffold (kernel-hub convention). The authoritative GB10 numbers
# today come from the Rust selftest micro-bench and
# ../../BENCH_GB10_K1.md / bench_gb10_k1.json (CUDA C++ track).
#
# Planned: steady-state CUDA-event latency, effective GB/s, peak VRAM vs
# (a) torch.cat + index_select/copy_, (b) torch.compile max-autotune,
# (c) per-slot Python ring buffer, (d) FlashInfer append_paged_kv_cache.
"""Benchmark entry point — currently a stub pending tvm-ffi bindings."""
import sys

if __name__ == "__main__":
    sys.exit("benchmark stub: build the kernel and wire tvm-ffi first")
