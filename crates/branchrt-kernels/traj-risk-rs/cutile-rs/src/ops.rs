//! Argument validation, kernel launches and tvm-ffi exports (scaffold).
//!
//! Mirrors `activation-cutile/src/ops.rs`: validate shapes/dtypes, pick the
//! `METRIC`/`GOAL_BATCH` const generics, launch `partial_distance` over
//! `B*T*V` programs, then `combine` over `B` programs. Export surface:
//! `traj_risk_score` via tvm-ffi so it can be called from PyTorch like the
//! CUDA fallback's `branchrt_traj_risk_launch`.
//!
//! BLOCKED: compiles only with tileiras >= 13.2; see CARD.md.

#![allow(dead_code)]

/// Metric selector shared with the CUDA fallback.
#[derive(Clone, Copy)]
pub enum Metric {
    L1 = 0,
    L2 = 1,
    Cosine = 2,
}
