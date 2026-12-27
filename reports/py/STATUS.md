# branchrt-py slice — status

**Date:** 2026-12-26 · **Host:** `spark-1240-tailscale` (aarch64, rustc 1.95.0, CPython 3.12.3) · **Scope:** `crates/branchrt-py/**`, `reports/py/**` only.

## Verdict

**PASS** — pure-Rust tests 8/8 (default features, `--offline`), extension-module build via maturin succeeds (abi3-py39 wheel), pytest 6/6, clippy clean on this crate.

## Files

| File | Contents |
|---|---|
| `crates/branchrt-py/Cargo.toml` | Standalone workspace root (`[workspace]`, root not editable). `pyo3` **optional** behind `python` feature; `extension-module` feature for maturin only. `crate-type = ["rlib","cdylib"]`. |
| `crates/branchrt-py/pyproject.toml` | maturin ≥1.7 <2; `module-name = "branchrt._native"`; `features = ["python","extension-module"]`; abi3 via pyo3 `abi3-py39`. |
| `src/lib.rs` | Module wiring; `python` module `#[cfg(feature="python")]`. |
| `src/errors.rs` | `StructuredError` — flat `{code, message, suggested_action, retryable}` from `BranchError`/`ErrorCode`. |
| `src/handles.rs` | `HandleRegistry<T>` — generational `StateHandle` slots; stale id/generation → `HandleExpired` (C1). |
| `src/dlpack.rs` | `DlpackImport`/`ImportExpectation`; parses `(code,bits)` dtypes; delegates fail-closed checks to `branchrt-arena`'s `DlTensorSpec::validate_import` (device+dtype+alignment+row-major strides; D2/D3). No unsafe, no capsule FFI. |
| `src/engine.rs` | `AdapterFactory` seam (generic over `WorldModelAdapter`), `MockAdapterFactory`, `EngineInner<A>`: `create_state` → `fork_state` → `execute` → `cancel`, `next_exec_id` prediction, caller-held `CancellationToken`s. |
| `src/python.rs` | `branchrt._native` module: `Engine`, `ModelHandle`, `StateHandle`, `ExecToken`, `RolloutResult`, `BranchError` (with `.code`/`.suggested_action`/`.retryable`), `validate_dlpack_import`, `error_codes`. Every blocking call inside `py.allow_threads` (D4); `MutexGuard` is taken **inside** the Ungil closure since guards are `!Send`. |
| `python/branchrt/__init__.py`, `py.typed` | Package importing `_native` with graceful fallback; pure-Python `dlpack_desc`/`dlpack_expect` descriptor builders + DLPack constants. |
| `tests/contract_tests.rs` | 7 Rust integration tests. |
| `tests_py/test_bindings.py` | 6 pytest cases (2 pure-Python, 4 native; native auto-skip if unbuilt). |

## Evidence (spark-1240, `CARGO_TARGET_DIR=~/projects/branchrt/target-py`, isolated)

- `cargo test --offline` → **8/8 passed** (1 unit + 7 integration), default features, 0 external deps needed.
- `cargo test --offline --features python` → same 8/8 (pyo3 0.23.5 compiled).
- `cargo clippy --all-targets [--features python]` → **0 warnings on branchrt-py** (one pre-existing `too_many_arguments` warning in sibling `branchrt-sched::executor::emit` — untouched, not in scope).
- `~/projects/branchrt/.venv/bin/maturin develop` → built `branchrt-0.1.0-cp39-abi3-linux_aarch64.whl`, editable install OK.
- `.venv/bin/python -m pytest tests_py -q` → **6/6 passed** incl. fail-closed DLPack (`shape_or_stride_mismatch` on wrong dtype/strides), stale-handle `handle_expired`, chunk-size-invariant scores, pre-cancelled token → `status="cancelled"` + `zero_leak`.

## Blockers encountered / resolved

1. `cargo test --offline` initially failed: `pyo3` not in the Spark cargo cache (even optional deps must resolve). Resolved by `cargo fetch` — crates.io reachable from Spark; lockfile now pins pyo3 0.23.5 + 12 transitive crates. If the cache is wiped, `--features python` requires one network fetch; default-feature tests need none.
2. pyo3 `default-features=false` dropped `macros` → fixed by adding `"macros"`.
3. `MutexGuard` held across `py.allow_threads` is `!Send` → restructured to lock inside the closure.
4. `strides=None` dict entry needed `Option<Vec<i64>>` extraction → fixed.
5. maturin required `project.version` and the `extension-module` feature split → fixed.

No remaining blockers. `~/aimsenv` untouched; new venv at `~/projects/branchrt/.venv` (maturin 1.17.1, pytest). Local machine ran no GPU/benchmark work; local files only synced via `tar | ssh` (crate dir only).

## Integration notes

- **Boundary respected:** path-deps on `branchrt-core/sched/arena` are read-only consumers. DAG order `core ← sched ← py` matches the blueprint; no edits to root `Cargo.toml` (crate is its own workspace root, same convention as sched/arena/mcp).
- **Deferred to later slices:** `DLManagedTensor` `extern "C"` deleter plumbing (D1) — needs the unsafe-permitted kernel bridge; this crate ships descriptor-level validation only. `PyCallbackAdapter` (Python-object `WorldModelAdapter`) — the `AdapterFactory` generic seam is in place (`engine.rs` is parameterized over `A`), but the PyObject adapter itself is not implemented in this slice.
- **GIL enforcement by design:** `engine.rs` contains zero Python types; GIL release can only live in `python.rs`, and every blocking entry point uses `allow_threads`. `PyEngine` wraps `Mutex<EngineInner>` (single-stream v0.2 serializes engine calls).
- **Exec-id prediction:** `next_exec_id()` mirrors the sched executor's sequential counter (ids consumed even on admission failure) so `ExecToken` can be pre-bound; documented in `engine.rs`.
- Wheel/install reusable on any Python ≥3.9 via abi3; `cargo test` still works without `extension-module` (link fix preserved).
