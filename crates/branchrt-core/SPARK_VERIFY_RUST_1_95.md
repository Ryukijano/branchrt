# BranchRT Runtime & Agent API — Phase-1 Spark Verification (`rustc 1.95.0`, `aarch64`)

> **Verified:** 2026-12-26 00:17 UTC (`Europe/London` local date 2026-12-26)
> **Host:** `spark-1240-tailscale` (`spark-1240`), `aarch64-unknown-linux-gnu`
> **Scope:** Verified the pinned Rust workspace (`Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `crates/branchrt-core/`) on DGX Spark. No code edits were required on either Windows or Spark.
> **Raw captured console log:** [spark_verify_rust_1_95.log](spark_verify_rust_1_95.log)

---

## 1. Verdict

**PASS — `cargo test` 7/7 passed (exit `0`), `cargo clippy -D warnings` clean with 0 warnings / 0 errors (exit `0`)** on ARM64 Linux with the pinned `rustc 1.95.0`.

---

## 2. Exact Toolchain

| Item | Verified Value |
|---|---|
| Active rustup toolchain | `1.95.0-aarch64-unknown-linux-gnu` (overridden by `/home/aimsgroupuol/projects/branchrt/rust-toolchain.toml`) |
| Pin in `rust-toolchain.toml` | `channel = "1.95.0"`, `components = ["rustfmt", "clippy"]` |
| `rustc` | `rustc 1.95.0 (59807616e 2026-04-14)` |
| `cargo` | `cargo 1.95.0 (f2d3ce0bd 2026-03-21)` |
| `rustup` (observed during setup) | `1.29.1` |
| Host architecture | `aarch64` (`aarch64-unknown-linux-gnu`) |

---

## 3. Commands, Exit Codes, and Results

Run from `~/projects/branchrt` on `spark-1240-tailscale` after sourcing `~/.cargo/env`.

| Command | Exit code | Result | Time (captured rerun, warm cache) |
|---|---:|---|---:|
| `cargo test --workspace --offline` | **`0`** | **7 passed, 0 failed, 0 ignored** (7 integration tests, 0 unit tests, 0 doc-tests) | `0.08 s` |
| `cargo clippy --workspace --all-targets --offline -- -D warnings` | **`0`** | **0 warnings, 0 errors** | `0.04 s` |

*Original teammate handoff (cold/initial run): `cargo test` exit `0` in `0.59 s`; `cargo clippy` exit `0` in `0.28 s`. The raw log linked above was captured in a warm-cache confirmation run after the teammate had been stopped by its quota; results are identical.*

### Passing tests (`tests/core_contracts.rs`)

1. `ledger_preflight_admission_and_suggested_chunk_robojepa_1b_model ... ok`
2. `unified_memory_gb10_vs_discrete_h200_l40s_accounting ... ok`
3. `typed_ids_and_generation_checks ... ok`
4. `transfer_policy_device_only_rejects_host_copy ... ok`
5. `adapter_trait_manifest_and_trace_json_serialization ... ok`
6. `dtype_byte_sizes_and_no_hidden_upcasts ... ok`
7. `deferred_reclamation_and_zero_leak_accounting ... ok`

---

## 4. Sync Scope

- Synced `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, and `crates/branchrt-core/` (excluding `target/`) from `D:\Projects\branchrt\` to `~/projects/branchrt/` on Spark via binary-safe `cmd.exe /c tar | ssh` (exit `0`).
- Left `bench/`, `crates/branchrt-kernels/`, `README.md`, `PLAN.md`, and `docs/` untouched.
- Local `D:\Projects\branchrt\` required **zero edits** — the workspace already compiled and passed as-is on Spark.

---

## 5. `aarch64-unknown-linux-gnu` Findings

- **Zero compile, link, or clippy issues** on ARM64 Linux.
- The zero-external-dependency `std` crate builds and tests cleanly **offline**.
- **Toolchain note:** Spark originally had `1.95-aarch64-unknown-linux-gnu` installed as its default alias. Setting `channel = "1.95.0"` caused `rustup 1.29.1` to auto-install `1.95.0-aarch64-unknown-linux-gnu` (6 components, identical compiler commit `59807616e`) alongside `1.95`. Both resolve to the exact same `rustc 1.95.0`; `rust-toolchain.toml` was intentionally left unchanged. The duplicate `1.95` alias can optionally be pruned on Spark if strict single-copy hygiene is desired.

---

## 6. Artifacts

- Raw verification log (local): [spark_verify_rust_1_95.log](spark_verify_rust_1_95.log) — also at `~/projects/branchrt/crates/branchrt-core/spark_verify_rust_1_95.log` on Spark.
- Source verified on Spark: `~/projects/branchrt/crates/branchrt-core/` and workspace manifests at `~/projects/branchrt/`.
