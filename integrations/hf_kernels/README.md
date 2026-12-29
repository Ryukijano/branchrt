# BranchRT × Hugging Face Kernels

This directory packages **only** BranchRT kernels that clear our upstream audit ([UPSTREAM_AUDIT_2026-12-28.md](UPSTREAM_AUDIT_2026-12-28.md)) and Gate-0 profiling discipline for distribution via [`huggingface/kernels`](https://github.com/huggingface/kernels) and [`kernel-builder`](https://github.com/huggingface/kernel-builder).

## Packages

| Package | Upstream Audit Class | Status | Manifest |
|---|---|---|---|
| `branchrt_kv_gather` (K1) | `BUILD_NOVEL_BRANCHRT` | Edition-6 package + ATen bindings **compiled & GPU-verified on GB10 (`sm_121a`, `torch 2.11.0+cu130`)** + metadata/CI tests green; **Nix/`kernel-builder` build & Hub upload pending** | [branchrt_kv_gather/build.toml](branchrt_kv_gather/build.toml) |
| `axial_rope_kv` | `WRAP_OR_EXTEND` | Deferred until `axial_rope_kv.cu` vectorization/div-mod tuning + fair hoisted-pointer re-benchmarks | [axial-rope-kv-rs/build.toml](../../crates/branchrt-kernels/axial-rope-kv-rs/build.toml) (scaffold) |
| `traj_risk` (K2) | `WRAP_OR_EXTEND` | Deferred until fair fp16 `torch.compile` + Triton comparison on L40S/H200 | [cutile-rs/build.toml](../../crates/branchrt-kernels/traj-risk-rs/cutile-rs/build.toml) (scaffold) |

## Design principles

1. **Single source of truth:** Canonical CUDA code lives in `crates/branchrt-kernels/cuda/`. Self-contained HF Hub packages copy it into `csrc/` via `scripts/sync_sources.py` and CI enforces byte-for-byte SHA-256 parity with `--check`.
2. **Dynamic namespace safety:** Extensions register via `TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ...)` so multiple kernel versions coexist safely in one Python process with zero `torch.ops` collisions.
3. **Fail-closed contracts:** Every PyTorch binding validates CUDA placement, contiguity, exact dtype (no silent casts), index rank/length equality, and optional `err_out` int32 buffers before launching.
4. **Verifiable provenance:** `scripts/generate_metadata.py` computes SHA-256 digests for every artifact inside `build/<variant>/` and validates them against `metadata.schema.json`.
5. **No premature publishing:** Hub uploads (`kernel-builder build-and-upload`) require explicit human approval, green multi-arch sanitizer coverage, and real Nix-built artifacts.

## CI build skeleton & Nix bootstrap

Nix/`kernel-builder` are **not** installed on the local Windows machine or on DGX Spark, so Hub builds run in GitHub Actions via [.github/workflows/hf-kernel-build.yml](../../.github/workflows/hf-kernel-build.yml). The workflow runs `sync_sources.py --check`, installs Nix (`DeterminateSystems/nix-installer-action`), generates `flake.lock` on the first run, builds with `nix run .#build-and-copy -L`, and verifies variant metadata.

**`flake.lock` does not exist yet** — it is generated on the first Nix/CI run. To pin it locally (on a machine with Nix):

```bash
cd integrations/hf_kernels/branchrt_kv_gather
nix flake lock   # creates flake.lock; commit it for reproducible builds
```

To trigger a build in CI, use **Actions → "HF Kernel Build (branchrt_kv_gather)" → Run workflow** (a `workflow_dispatch`). The `upload` input defaults to `false` — a plain dispatch only builds and verifies. Setting `upload: true` additionally uploads the already-built artifacts through `kernel-builder upload --create-pr` using the `HF_TOKEN` secret; **this requires explicit human approval** and still submits via PR, never straight to Hub main.
