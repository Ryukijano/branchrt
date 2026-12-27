---
license: apache-2.0
tags:
  - cutile
  - rust
  - branchrt
---

# traj-risk-cutile

BranchRT K2 Mode A latent goal-distance scoring, ported to Rust with
[cuTile Rust](https://github.com/NVIDIA/cuda-rust).

Computes, for `z: [B, T, V, P, D]` and `goal: [V, P, D]` (or `[B, V, P, D]`):

- `step_dist[b, t, v]` — per-view distance (L1 / L2 / per-token cosine),
  zeroed where `t >= valid_len[b]`.
- `score[b]` — discounted sum `Σ_t γ^t · Σ_v w_v · step_dist[b, t, v]`.

Accumulation is always `f32`, matching `reference/traj_risk_ref.py` and the
CUDA C++ fallback `cuda/traj_risk_reduce.cu`.

## Status

**Blocked, not yet compiled.** Requires `tileiras >= 13.2` (see
`build.toml`); the GB10 dev box (`spark-1240-tailscale`) ships CUDA 13.0.88
with no `tileiras`/`cuda.tile` and no Nix. The verified implementation is the
CUDA C++ fallback in `../cuda/`, which passes 11/11 parity and all four
compute-sanitizer tools. This crate is the port target for the `rust-cutile`
backend once a CUDA ≥ 13.2 toolchain is available.

## Layout (kernels-community-rs conventions)

- `src/lib.rs` — module root (`device` kernels, `ops` launches/exports).
- `src/device.rs` — `#[cutile::module]` device kernels.
- `src/ops.rs` — argument validation, launches, tvm-ffi exports.
- `build.toml`, `flake.nix` — HF `kernel-builder` configuration.
