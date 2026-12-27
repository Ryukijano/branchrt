# Agent instructions — BranchRT

Read `docs/architecture_blueprint.md`, `docs/gate0_bottleneck_spec.md`, `docs/v01_kernel_shortlist.md`, and `PLAN.md` before changing code. `PHASE1_REPORTS.md` indexes the frozen Phase-1 evidence.

## Boundaries

- Do not edit `D:\Projects\world_models_interpra`, `D:\Projects\geosurg_miccai2027`, or existing checkpoints/results. Integrate through shims under `integrations/`.
- Do not commit, push, open PRs, or publish to Hugging Face unless the human explicitly confirms that specific action.
- Never read, copy, store, or log SSH keys, certificates, passwords, tokens, or `.sync_tmp` files.
- Preserve existing reports, JSON, traces, and source under `crates/branchrt-kernels/`; extend rather than overwrite.

## Local Windows checks

```bash
cd /d/Projects/branchrt
cargo test --workspace --offline
cargo clippy --workspace --all-targets --offline -- -D warnings
pytest crates/branchrt-kernels/reference -q
```

## DGX Spark (`spark-1240-tailscale`)

- `ssh -o BatchMode=yes spark-1240-tailscale` is live for the user `aimsgroupuol`.
- Source `~/.cargo/env`; use `~/aimsenv/bin/python` for torch `2.11.0+cu130`.
- CUDA is at `/usr/local/cuda-13.0/bin/` (invoke explicitly). GPU is GB10 `sm_121`; compile with `sm_121a`.
- Keep `MemAvailable >= 25 GiB` before GPU runs. Use `/usr/local/cuda-13.0/bin/compute-sanitizer` with `--target-processes all --error-exitcode 1`; `--padding 256` for memcheck.
- Nix/`kernel-builder` are not installed; installer needs privilege. Do not modify system CUDA/driver without approval.

## Research clusters

- Calder/Aire: `bash cluster/status.sh`; use `bash cluster/login_window.sh both` for human Duo login. All ordinary ssh/scp use `-o BatchMode=yes`. Compute belongs inside Slurm jobs.
- Isambard-AI Phase 2: `u6xn.aip2.isambard`, aarch64 GH200, container `/projects/u6xn/sif-images/pytorch_26.09-py3.sif`; login nodes have no GPUs. Real checkpoint tests need Clifton login; never handle credentials.

## Durable execution notes — 2026-12-26

- Non-interactive SSH to Spark does not source the login PATH; invoke cargo with `ssh ... 'PATH="$HOME/.cargo/bin:$PATH" ...'` and quote `$HOME` for remote expansion.
- Independent crate slices may use temporary standalone `[workspace]` tables, but they must be removed when integrating into the root workspace.
- After parallel implementation, run remote `cargo fmt --all`, `cargo test --workspace --offline`, and `cargo clippy --workspace --all-targets --offline -- -D warnings` before archiving; worker-local green results do not prove workspace integration.
- Final archive hash metadata must be written after creating the archive and should not be self-included, otherwise the hash is circular.
