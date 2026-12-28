# Benchmark Fairness Fixes — 2026-12-28

**Scope:** write-capable harness-only remediation for audit findings **F1**, **F5**, and the harness half of **F6** in [AUDIT_2026-12-28.md](AUDIT_2026-12-28.md).  
**Boundary compliance:** only the two owned `verify_spark.py` files and this report were changed. No CUDA kernel source, runtime crates, integrations, README/status/docs, logs, or raw benchmark JSON were edited. No remote GPU jobs were run; no commit/push was made.

---

## 1. F1 — K2 `traj-risk-rs` baseline correctness

### Patch rationale

File: `crates/branchrt-kernels/traj-risk-rs/verify_spark.py`

1. **Same input dtype/bytes for all timed paths.** `z` and `goal` remain `torch.float16` benchmark inputs. The new `latent_goal_score_eager()` helper (lines 116–157) performs `.float()` inside the timed callable instead of using pre-materialized `zf = z.float()` / `gf = goal.float()` tensors. Thus eager and `torch.compile` read the same external fp16 input tensors as the BranchRT kernel. The benchmark JSON explicitly notes that eager still materializes fp32 intermediates while Inductor may fuse them; equality is claimed for external input dtype/bytes, not total intermediate traffic.
2. **Complete scoring semantics.** The baseline now implements the same L1/L2/cosine math contract as the reference, returns both `score` and `step` (the `step_dist` output), applies the discount `gamma`, and applies `valid_len` with explicit `torch.where` masking so masked NaN/Inf values are not multiplied into valid outputs. The performance benchmark keeps the historical full-horizon case (`valid_len == T` for every batch) and labels it as such; nontrivial masking is validated in the CPU self-test rather than silently changing the memory-traffic workload. This matters because a dense PyTorch baseline cannot skip data-dependent invalid rows without a different gather/control-flow implementation.
3. **Uniform timing.** `BENCH_WARMUP = 5` and `BENCH_ITERS = 20` (lines 24–25) are used for BranchRT, eager, and `torch.compile` in `run_bench()` (lines 278–344). The old `warmup/iters` combinations (`3/15`, `1/3`, `2/5`) are gone.
4. **`torch.compile` failure is a real failure.** The `try/except` that used to write `"torchcompile_error"` into otherwise successful JSON was removed. `torch.compile(eager, fullgraph=True)` and its first invocation now propagate exceptions naturally, so the process exits nonzero before benchmark JSON can be written as a success.
5. **Legacy results are explicitly quarantined.** New output metadata uses `benchmark_schema = "fair_fp16_input_cast_inside_timed_callable_v1"`, defines the speedup fields, and includes `legacy_unfair_comparison_notice` (lines 336–341). Archived pre-fix K2 eager/`torch.compile` comparisons remain invalid and must not be compared with new results.
6. **Windows-compatible self-checks.** `--self-test` runs without CUDA or a `.so`: it checks CPU baseline semantics against `latent_goal_score_ref` for all three metrics in fp32/fp16, checks masked-NaN behavior, and performs AST static checks that `run_bench` does not pre-materialize `zf/gf`, passes `metric/gamma/valid_len`, compiles the same eager callable, does not catch compile errors, and uses uniform timing constants.

---

## 2. F5 — RoPE/KV pointer-table benchmark pollution

### Patch rationale

File: `crates/branchrt-kernels/axial-rope-kv-rs/verify_spark.py`

1. **Pointer-table construction is hoisted.** `prepare_ptr_arrays()` (lines 63–76) constructs all five `int64` device pointer tables once and returns both the owning tensors and their device addresses. `launch_prepped()` (lines 79–95) launches using those prebuilt tables.
2. **The timed closure performs no device tensor construction.** In `run_bench()` (lines 263–299), `prepared_ptrs` is created before the `run()` closure. The closure calls only `launch_prepped`; it no longer calls `launch()` in a form that internally executes five `torch.tensor(..., device="cuda")` HtoD constructions per measured iteration. `prepared_ptrs` remains captured for tensor lifetime safety.
3. **Scalar host synchronization is avoided in the timed harness path.** The AST self-check rejects `torch.tensor`, `.item()`, `.cpu()`, and `.numpy()` inside the timed closure. Remaining `.data_ptr()` and stream queries in `launch_prepped()` are host metadata/driver queries, not device synchronization or scalar tensor reads.
4. **Uniform timing.** RoPE benchmarking now also uses `warmup=5, iters=20` through the shared constants.
5. **Legacy results are explicitly quarantined.** Output metadata uses `benchmark_schema = "hoisted_device_pointer_tables_v1"` and a `legacy_unfair_comparison_notice` (lines 294–298). Archived pre-fix RoPE timings included five CUDA pointer-table HtoD constructions per iteration and are not comparable with the fixed schema.
6. **Kernel-side scalar inefficiency is documented, not hidden.** The CUDA kernel still uses scalar two-element loads/stores and runtime 64-bit div/mod indexing. Those cannot be removed honestly from this harness-only patch without editing `cuda/axial_rope_kv.cu`, which was outside the permitted ownership boundary. The benchmark JSON therefore includes `residual_kernel_caveat` (lines 289–293), and fresh measurements must distinguish the harness fix from any future kernel-source optimization.
7. **Windows-compatible self-checks.** `--self-test` runs without CUDA or a `.so`: it validates CPU pointer-table contents/lifetimes, runs a small CPU `fused_ref` ring-wrap smoke test, and AST-checks that pointer tables are prepared before the timed closure and not reconstructed inside it.

---

## 3. F6 — compile-error propagation status

The K2 harness half of F6 is fixed: compile failures are uncaught and therefore produce nonzero process failure. This does **not** fix the Calder environment itself. Calder H200 still needs a benchmark environment with working Python development headers (`Python.h`) and a documented PyTorch version, ideally aligned with the other target systems, before any `torch.compile` comparison is meaningful. Other compile-baseline harnesses outside this task's ownership (notably the K1 verifier cited by F6) were not edited and still need the same fail-nonzero audit.

---

## 4. Local validation performed on Windows (no CUDA benchmark, no `.so`)

Exact commands run from `D:\Projects\branchrt`:

```bash
python -m py_compile \
  crates/branchrt-kernels/traj-risk-rs/verify_spark.py \
  crates/branchrt-kernels/axial-rope-kv-rs/verify_spark.py

python crates/branchrt-kernels/traj-risk-rs/verify_spark.py --self-test
python crates/branchrt-kernels/axial-rope-kv-rs/verify_spark.py --self-test
```

Observed output:

```text
self-test PASS: CPU baseline semantics + static benchmark fairness checks
self-test PASS: CPU pointer-table/reference checks + static benchmark hoisting checks
```

Reference/unit tests:

```bash
python -m pytest \
  crates/branchrt-kernels/traj-risk-rs/reference \
  crates/branchrt-kernels/axial-rope-kv-rs/reference -q
```

Observed: `6 passed in 2.77s`.

Extended axial-rope test directory run:

```bash
python -m pytest \
  crates/branchrt-kernels/axial-rope-kv-rs/tests \
  crates/branchrt-kernels/axial-rope-kv-rs/reference \
  crates/branchrt-kernels/traj-risk-rs/reference -q
```

Observed: `8 passed, 6 skipped in 2.65s` (the six skips are CUDA/.so-dependent tests on this Windows host).

Additional CPU-only Dynamo graph-capture smoke check (not an Inductor performance test):

```bash
python - <<'PY'
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path('crates/branchrt-kernels/traj-risk-rs').resolve()))
import verify_spark
z = torch.randn(2, 3, 2, 4, 5, dtype=torch.float16)
g = torch.randn(2, 4, 5, dtype=torch.float16)
w = torch.tensor([1.0, 0.5])
vl = torch.tensor([2, 1], dtype=torch.int32)

def eager():
    return verify_spark.latent_goal_score_eager(z, g, w, metric='l1', gamma=0.9, valid_len=vl)
compiled = torch.compile(eager, fullgraph=True, backend='aot_eager')
s, st = compiled()
rs, rst = verify_spark.latent_goal_score_ref(z, g, w, metric='l1', gamma=0.9, valid_len=vl)
print('aot_eager compile parity', torch.allclose(s, rs, atol=2e-5, rtol=2e-5), torch.allclose(st, rst, atol=2e-5, rtol=2e-5))
PY
```

Observed: `aot_eager compile parity True True` (PyTorch also warned that Triton is unavailable for unrelated flop counting on this Windows host).

Whitespace check:

```bash
git diff --check -- \
  crates/branchrt-kernels/traj-risk-rs/verify_spark.py \
  crates/branchrt-kernels/axial-rope-kv-rs/verify_spark.py
```

Observed: exit 0 (only Git's Windows LF-to-CRLF advisory for the pre-existing line-ending setting).

---

## 5. Remaining measurement work — still required before public claims

These patches correct the harness but do **not** create new performance evidence. Fresh measurements are still required:

1. **Aire L40S (`sm_89`):** rerun K2 parity + fair eager/`torch.compile` benchmark and RoPE parity + hoisted-pointer benchmark. Do not compare against the archived pre-fix timings except as a labeled invalid legacy artifact.
2. **Calder H200 (`sm_90`):** first repair the compile environment (`Python.h` availability and documented torch/Python versions), then rerun the same fair benchmarks. Confirm process exit status is nonzero if any compile baseline fails.
3. **DGX Spark GB10 (`sm_121a`):** optional smoke/regression run after the harness patch, but it does not substitute for L40S/H200 cross-architecture evidence.
4. **RoPE kernel-source optimization is still separate.** If/when ownership permits editing `cuda/axial_rope_kv.cu`, evaluate vectorized wider loads/stores and reduced-width or precomputed indexing/divide elimination without changing kernel semantics, then rerun sanitizers and benchmarks. The current patch intentionally does not claim that kernel-side win.
5. **No headline speedup should be published** until fresh raw JSON and logs exist for the fixed schema on L40S and H200, with provenance (GPU, CUDA, torch, Python, warmup/iters, schema string) recorded alongside them.

---

## 6. Files changed by this remediation

- `crates/branchrt-kernels/traj-risk-rs/verify_spark.py`
- `crates/branchrt-kernels/axial-rope-kv-rs/verify_spark.py`
- `reports/verification/BENCHMARK_FAIRNESS_FIXES.md`

No closely related benchmark helper file required modification: `axial-rope-kv-rs/benchmarks/benchmark.py` calls `verify_spark.run_bench(lib)` and inherits the fixed behavior unchanged.
