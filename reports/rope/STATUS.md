# axial-rope-kv-rs — STATUS (2026-12-26)

Scope: `crates/branchrt-kernels/axial-rope-kv-rs` only. All GPU work ran on
**DGX Spark `spark-1240-tailscale`** (NVIDIA GB10, `sm_121a`, CUDA 13.0.88,
torch 2.11.0+cu130 via `~/aimsenv/bin/python`). No local GPU/benchmark runs.

## What was done

1. **cuda-oxide Rust track implemented** — `src/main.rs` (~810 lines), Cargo
   scaffold (`Cargo.toml`, `rust-toolchain.toml`) pinned to Spark's verified
   toolchain: `nightly-2026-08-28`, `NVlabs/cuda-oxide` rev
   `55fa80345539beebb59a657c2c4498cb591bf224`, `cuda-core 0.3.1`.
   - Two kernels: `axial_rope_kv_f32` and `axial_rope_kv_u16` (fp16/bf16 via
     pure bit-level RNE conversion, no libdevice).
   - Same index math and single-launch multi-layer fusion as the verified
     `.cu`; per-layer pointer table replaced by stacked contiguous layer
     blocks (cuda-oxide kernels take slices, not device pointer arrays) —
     documented ABI difference, not a semantic one.
   - Selftest built with `cargo oxide build -- --release` (19.0s first build,
     2.1s rebuild) and run on GB10.
2. **HF Kernel Hub scaffolding (not published)**: `build.toml` (edition 6,
   `backends=["cuda"]`), `flake.nix` (kernel-builder pattern, never evaluated),
   `CARD.md`, `tests/test_axial_rope_kv.py`, `benchmarks/benchmark.py`.
3. **nvcc warning fix**: `constexpr int DTYPE_BF16` marked `[[maybe_unused]]`
   in `cuda/axial_rope_kv.cu`. Zero behavior change (the constant was never
   read; bf16 remains the implicit else-branch). Confirmed: clean rebuild
   emits **no warnings**.

## Exact evidence

### CUDA C++ fallback (re-verified after the one-line attribute change)
- `verify_spark.py --bench` → `reports/axial_rope_gb10.json`: **parity 7/7 PASS**
  (fp32/fp16/bf16 × bias on/off + ring_pos=-1 sentinel; max_abs ≤ 9.5e-7 fp32).
- nvcc rebuild: `nvcc -arch=sm_121a -O3 -lineinfo -std=c++17 -shared -fPIC`
  → **zero warning output**, `libaxial_rope_kv.so` 1020K.
- Benchmark `L=7,B=128,Hq=Hkv=4,N=602,D=128,T=8,S=602,fp16`:
  - this session: median **15.32–15.41 ms**, ~**179–180 GB/s** effective
    (`reports/axial_rope_gb10.json`, `reports/bench_gb10.json`);
  - prior run (pre-change, same binary contract): **13.255 ms / 208.4 GB/s**.
  - Delta is run-to-run clock/thermal variance, not caused by the attribute
    change (no code-path difference).
- Raw sanitizers previously clean (0 errors): `reports/san.json`, `reports/logs/`
  — not rerun; kernel code unchanged apart from the attribute.

### cuda-oxide track
- `./target/release/axial-rope-kv-rs` on GB10: **8/8 PASS**
  - `f32_bias{False,True}` + `f32_ring_sentinel`: max_abs = **0.0** (bitwise,
    after matching device FMA contraction with `mul_add` in the host ref).
  - `u16_{fp16,bf16}_bias{False,True}` + `u16_fp16_ring_sentinel`: **0 bit
    mismatches** in q_out/k_out/cache (bit-identical to host fp32 math + RNE).

### Artifact checksums (Spark copy)
- `cuda/axial_rope_kv.cu` sha256 `627f65280ea5…`
- `src/main.rs` sha256 `586a0e0574ab…`

## Remaining gaps / blockers

- **HF publish NOT ready.** `nix`, `hf-kernel-builder`/`kernel-builder`,
  `tvm-ffi`, and HF auth are absent on Spark and locally
  (`TOOLCHAIN_PINS_SPARK.md` §4). `flake.nix`/`build.toml` are scaffolds —
  never evaluated by kernel-builder.
- cuda-oxide track has **no benchmark and no sanitizer pass yet** (selftest
  parity only); the `.cu` remains the verified/benchmarked artifact.
- cuda-oxide ABI is stacked-layer, not pointer-table; a `tvm-ffi`/DLPack host
  binding does not exist on either track.
- fp16/bf16 NaN payloads collapse to canonical quiet NaN (finite inputs and
  Inf are bit-exact).
- `pytest` is not installed in `~/aimsenv`; `tests/` runnable via system
  pytest or after `pip install pytest`. `verify_spark.py` is authoritative.
- Benchmark variance (13.3 vs 15.4 ms) uncharacterized — re-measure with
  locked clocks or more iters before quoting a single headline number.

## Next actions

1. Provision Nix + `hf-kernel-builder` + HF token → run
   `hf-kernel-builder check-config`, `build-and-copy -L` against `build.toml`.
2. Add tvm-ffi/DLPack wrapper + `ops.backend_info()` when `tvm-ffi` lands.
3. Benchmark + `compute-sanitizer` on the cuda-oxide binary (it is a bin
   crate; sanitizer needs the kernel launched from the selftest under
   `compute-sanitizer --target-processes all`).
4. Gate-0 reminder: this kernel is shortlist item **#4 (watch)** — promotion
   still requires post-RoPE-table-caching `nsys` evidence ≥10% of step time.


## 2026-12-29 UTC Update — Task T6 Vectorized Axial RoPE+KV (GB10 Verified)

- **Kernel changes (`crates/branchrt-kernels/axial-rope-kv-rs/cuda/axial_rope_kv.cu`):** Split Q/K kernels, scalar dtype templates (`float`/`__half`/`__nv_bfloat16`), `FastDiv32` replacing runtime 64-bit div/mod, 16-byte `uint4`/`float4` 4-pair fast path with per-layer `is_aligned16` fallback, and `__CUDACC_VER_*` dynamic version tag. `nvcc -O3 -arch=sm_121a -lineinfo -Xptxas=-v` reports `0` stack/spills (`36–48` regs).
- **Spark GB10 fair verification (`reports/rope/gb10_rope_vec_fair.json`, `hoisted_device_pointer_tables_v1`, warmup=5, iters=20):**
  - Parity: **7/7 PASS**
  - Throughput: **`12.001 ms` (`11.980 ms` min) / `230.11 GB/s`** (99.2% of GB10 `231.9 GB/s` DRAM triad; up from pre-T6 `13.255–15.414 ms`)
  - Compute Sanitizer (4/4): **3/3 compact PASS** with `0 errors / 0 hazards` (`reports/rope/logs/gb10_rope_vec_{memcheck,racecheck,initcheck,synccheck}.log`).
- **Cluster re-runs:** Aire L40S (`10267615` holds pre-T6 baseline) and Calder H200 (`1427560` holds pre-T6 baseline) have **not** re-run the vectorized RoPE kernel yet.
