//! `branchrt-py` — PyO3 + Maturin bindings for BranchRT (v0.2/v0.3 slice).
//!
//! # Layering
//!
//! Everything outside the `python` cargo feature is **pure Rust** with no
//! PyO3, CUDA, tokio, or network dependency, so the full contract —
//! generational handles (C1), structured error conversion, DLPack descriptor
//! validation (D2/D3), and the mock-engine create/fork/execute/cancel path —
//! is testable with `cargo test --offline`.
//!
//! The `python` feature (enabled by Maturin via `pyproject.toml`) adds the
//! `branchrt._native` extension module: `Engine`, `ModelHandle`,
//! `StateHandle`, `RolloutResult`, a `BranchError` exception carrying the
//! stable `ErrorCode`, and a Python-callback adapter seam. Invariant D4 is
//! enforced structurally: every potentially blocking entry point releases the
//! GIL with `py.allow_threads(...)`; Python callbacks re-acquire it strictly
//! inside the adapter boundary while holding no locks.
//!
//! # What this slice deliberately does not do
//!
//! - No `unsafe`/FFI: `DLManagedTensor` `extern "C"` plumbing (D1) lands with
//!   the kernel bridge; here only descriptor-level validation ships.
//! - No scheduling logic duplicated in Python: `Engine` delegates to
//!   `branchrt-sched`'s executor.
//! - No CUDA: the in-process backend is `branchrt-sched`'s `MockAdapter`
//!   behind the `AdapterFactory` seam.

#![warn(missing_docs)]

pub mod dlpack;
pub mod dlpack_capsule;
pub mod engine;
pub mod errors;
pub mod handles;

#[cfg(feature = "python")]
pub mod callback;
#[cfg(feature = "python")]
pub mod python;
