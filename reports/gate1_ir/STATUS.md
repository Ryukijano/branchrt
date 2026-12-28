# Gate 1 IR, Public Python API & Revised Architecture — Status

**Date:** 2026-12-28 · **Scope:** Helper 2 exclusive files (`branchrt-core` policy/schema IR, `branchrt-py` 3-layer public API, `docs/REVISED_ARCHITECTURE_2026-12-28.md`, `reports/gate1_ir/`).

## Verdict

**PASS_WITH_OFFLINE_WORKSPACE_NOTE** — Standalone zero-dep `branchrt-core` compiles and passes **14/14** tests (`core_contracts` 7/7 + `schema_contracts` 7/7), `clippy --all-targets -- -D warnings` clean on pinned `1.95.0`, `rustdoc -D warnings` clean, `cargo fmt -p branchrt-core -- --check` clean, and `pytest` passes **7 passed / 5 skipped** (6/6 `test_api_layers.py`, 1 pure-Python `test_bindings.py`, 5 Linux-native tests skipped on Windows).

**Workspace lockfile note:** Running `cargo test -p branchrt-core --offline` against the root workspace failed before compiling `branchrt-core` because sibling `branchrt-mcp` locks `serde_derive 1.0.230` → `proc-macro2 1.0.112`, which is absent from this Windows host's offline crates cache (only `1.0.107` is cached). `branchrt-core` itself remains strictly zero-dep and was verified standalone via a scratch zero-dep manifest replicating the exact workspace lints (`unsafe_code = "forbid"`, `missing_docs = "warn"`, `clippy::all = "warn"`). Re-run workspace-level `cargo test --workspace --offline` on DGX Spark during integration.

## Deliverables

| File | Summary |
|---|---|
| `crates/branchrt-core/src/policy.rs` | Added `PrefixInvariance`, `ForkSemantics`, `OptimizationLayer`, `StateComponentKind` (preserving all existing types & signatures). |
| `crates/branchrt-core/src/schema.rs` | New control-plane `StateSchema` → validated flat SoA `CompiledStateLayout` addressed by `ComponentSlot(u16)` + `BranchSlot(u32)` (bridged from existing `BranchId(u64)`). Fail-closed alignment/overflow/shareability/page-alignment validation + constructors for RoboJEPA-22M (602/608), V-JEPA 2-AC (258/259 interleaved `[a, s, (e), x]`, padded 272, NOT exact page-aligned), LeWorldModel PushT (`1 [CLS]`, `hist=3`, `3*192*sizeof(dtype)`, Layer 1 standalone), and Cosmos3-Nano (6 components incl. `ActiveNoisyChunk` non-shareable mid-chunk). |
| `crates/branchrt-core/src/lib.rs` | Re-exported new `policy` and `schema` types and constants without removing any existing exports. |
| `crates/branchrt-core/tests/schema_contracts.rs` | 7 integration/contract tests covering policy semantics, alignment & compact slots, all 4 model schemas, fail-closed invariants, and overflow/duplicate rejection. |
| `crates/branchrt-py/python/branchrt/api.py` | Pure-Python 3-layer API: `optimize(...)`, `OptimizedModel`, `OptimizationPlan`, `ModelInspection`, `OptimizationLayer`, `ComponentSchema`, `StateSchemaSpec`, `WorldStateRef`, `WorldEngine`. Honest capability reporting; `backend="cuda"` raises `NotImplementedError` without silent fallback; `backend="auto"` resolves to metadata-only `"schema"` mode; `backend="mock"` explicitly marks synthetic CPU dry-runs. |
| `crates/branchrt-py/python/branchrt/__init__.py` | Re-exported new `api.py` symbols while preserving all existing exports and `_native` fallback behavior. |
| `crates/branchrt-py/tests_py/test_api_layers.py` | 6 pytest tests verifying Layer-1 independence, input validation, V-JEPA 2-AC 258/259 rejection of false page alignment, Cosmos3-Nano 6-component invariants, honest CUDA/native/auto errors, explicit mock tie-breaking, and preserved legacy exports. |
| `docs/REVISED_ARCHITECTURE_2026-12-28.md` | Canonical revised architecture synthesizing Gemini's spec + all 10 Dec 28 architectural corrections, scoped vLLM-Omni RFC #4497 analysis, conformal branch-and-verify math, 6-stage roadmap, diffusion caching matrix, 4-track kernel audit, hardware/DLPack/`cudaMallocManaged` caveats, and independent verifier role separation. |

## Verification Evidence (Local Windows Host)

- Toolchains: `rustc/cargo 1.95.0-x86_64-pc-windows-msvc` (clippy, rustdoc, fmt), `stable-x86_64-pc-windows-gnullvm` (linking & running unit/integration tests, since MSVC `link.exe` is absent), `Python 3.13.16`, `pytest 9.2.0`.
- `cargo fmt -p branchrt-core -- --check` → exit `0`.
- `cargo +1.95.0-x86_64-pc-windows-msvc clippy --all-targets --offline -- -D warnings` (standalone `branchrt-core` manifest) → exit `0`, 0 warnings.
- `RUSTDOCFLAGS="-D warnings" cargo +1.95.0-x86_64-pc-windows-msvc doc --no-deps --offline` (standalone `branchrt-core` manifest) → exit `0`, 0 warnings.
- `cargo +stable-x86_64-pc-windows-gnullvm test --offline` (standalone `branchrt-core` manifest, short temp target dir) → exit `0`, `core_contracts`: **7/7**, `schema_contracts`: **7/7** (**14/14** passed).
- `PYTHONPATH=D:\Projects\branchrt\crates\branchrt-py\python python -m pytest crates/branchrt-py/tests_py/test_api_layers.py crates/branchrt-py/tests_py/test_bindings.py -q` → exit `0`, **7 passed, 5 skipped**.
- Workspace `cargo test -p branchrt-core --offline` / `clippy` → exit `101` due to missing `proc-macro2 1.0.112` in local offline cache for sibling `branchrt-mcp` (not caused by `branchrt-core`).

## Fixes Made During Verification

1. Added explicit lifetime `'a` to `validate_component<'a>` in `schema.rs` so `BTreeSet<&'a str>` borrows match `&'a StateComponentSpec`.
2. Replaced `chunk_tokens % page_tokens == 0` with `chunk_tokens.is_multiple_of(page_tokens)` in `schema.rs` to satisfy `clippy::manual_is_multiple_of` under `rust-version = "1.89"` / clippy `1.95.0`.
3. Formatted `schema.rs` and `schema_contracts.rs` with `cargo fmt -p branchrt-core`.

## Pending Integration Checks (Not Claimed Done)

- Run root workspace `cargo test --workspace --offline` and `cargo clippy --workspace --all-targets --offline -- -D warnings` on DGX Spark (where `proc-macro2 1.0.112` is cached).
- Run `pytest crates/branchrt-py/tests_py -q` inside Spark's `.venv` to exercise the 5 Linux-native `_native.abi3.so` tests alongside `test_api_layers.py`.
- Wire `WorldEngine` to real CUDA kernels and `PyCallbackAdapter` in Stage 1A/1B (currently fails closed with `NotImplementedError`).
