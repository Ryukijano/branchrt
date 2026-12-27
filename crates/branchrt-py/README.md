# branchrt-py

PyO3 + Maturin bindings for BranchRT (v0.2/v0.3 slice).

## Layout

- `src/` — Rust side. Everything except `src/python.rs` and the `pyo3`
  dependency compiles **without** the `python` cargo feature, so the pure
  contract tests run on hosts with no crates.io access
  (`cargo test --offline`).
- `python/branchrt/` — the `branchrt` Python package; the compiled extension
  is imported as `branchrt._native`.
- `tests/` — Rust integration tests (no Python, no CUDA, no network).
- `tests_py/` — pytest suite; auto-skips when `branchrt._native` is not built.

## Build

```bash
cd crates/branchrt-py
maturin develop --release            # needs a venv on PATH
python -m pytest tests_py -q
```

## Test without Python / without network

```bash
cd crates/branchrt-py
cargo test --offline                 # pure-Rust contract tests
```

## Design rules (blueprint §2.4)

- **D4 GIL separation:** every `Engine` method that can block or launch work
  wraps the call in `py.allow_threads(...)`. Python never holds the GIL while
  the executor runs.
- **D1/D2/D3 DLPack:** this slice ships descriptor-level import validation
  (`validate_dlpack_import`, fail-closed on device/dtype/alignment/strides —
  never a silent `.contiguous()`) and read-only flag propagation. The
  `extern "C"` `DLManagedTensor` plumbing lands when the unsafe-permitted
  kernel bridge exists; this crate is `#![forbid(unsafe_code)]`-clean by
  policy and adds no unsafe FFI.
- **Callback seam:** adapters register through the `AdapterFactory` /
  `StepCallbacks` seam in `engine.rs`; under `--features python` a
  `PyCallbackAdapter` re-acquires the GIL strictly inside the adapter boundary
  and holds no locks across the call.
- **Errors:** every `BranchError` maps to `branchrt.BranchError` with stable
  `.code`, `.suggested_action`, and `.retryable` attributes — the same
  `ErrorCode` strings the MCP/CLI/gRPC transports emit.
