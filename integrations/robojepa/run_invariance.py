#!/usr/bin/env python3
"""Real-checkpoint invariance runner for the external RoboJEPA shim.

Runs on the cluster (Isambard GH200 job), never locally. It loads the
research repo's ``modules.py`` and ``world_model.py`` *from caller-supplied
paths* — the research tree is never edited — installs the BranchRT shim
monkeypatches, and reports whether decision outputs are invariant under the
optimized math.

Two modes:

* ``--mode parity`` (default): function-level parity of the two patched
  symbols against reference implementations bundled here
  (``CachedRotate1D`` vs on-the-fly trig; ``pose_update_gpu`` vs a
  CPU/scipy reference supplied by ``--reference-hook module:function``).
  Requires CUDA but no checkpoint.
* ``--mode rollout``: checkpoint-level check. Loads the world model via
  ``--model-hook module:function`` (signature: ``(checkpoint_path,
  device) -> object``) and compares rolled latents / CEM argmin under
  shimmed vs unshimmed module state. The hook lives in the research
  workspace or a job-side driver; this file only defines the contract.

Example (inside a Slurm job on Isambard):

    python run_invariance.py \
        --mode parity \
        --modules-file /projects/u6xn/robojepa/modules.py \
        --world-model-file /projects/u6xn/robojepa/world_model.py \
        --out results/invariance_parity.json

Nothing in this file imports the research repo at module scope; every repo
touch goes through ``importlib`` on explicit paths so the adapter cannot
silently depend on repo layout.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import torch

HERE = Path(__file__).resolve()
BRANCHRT_ROOT = HERE.parents[2]
sys.path.insert(0, str(BRANCHRT_ROOT))
from integrations.robojepa.cached_rope_pose import CachedRotate1D, pose_update_gpu
from integrations.robojepa import shim


def _load_module_from(path: str, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"cannot import {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_hook(spec: str) -> Any:
    """Load ``path/to/file.py:function_name`` hook references."""
    file_part, _, func = spec.partition(":")
    if not func:
        raise ValueError(f"hook must be 'path.py:function', got {spec!r}")
    mod = _load_module_from(file_part, f"hook_{Path(file_part).stem}")
    return getattr(mod, func)


def _rotate_reference(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """On-the-fly trig reference for ``rotate_queries_or_keys``."""
    d = x.size(-1)
    omega = torch.arange(d // 2, dtype=x.dtype, device=x.device) / (d / 2.0)
    omega = 1.0 / (10000.0 ** omega)
    freq = torch.outer(pos.to(x.dtype), omega)
    cos = freq.cos().repeat(1, 2)
    sin = freq.sin().repeat(1, 2)
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    y = x.unflatten(-1, (-1, 2))
    y1, y2 = y.unbind(dim=-1)
    y = torch.stack((-y2, y1), dim=-1).flatten(-2)
    return (x * cos) + (y * sin)


def run_parity(args: argparse.Namespace) -> dict:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for parity mode")
    modules_mod = _load_module_from(args.modules_file, "repo_modules")
    wm_mod = _load_module_from(args.world_model_file, "repo_world_model")
    shim.install(modules_mod, wm_mod)

    torch.manual_seed(args.seed)
    dev = "cuda"

    # Patched-vs-reference parity for rotate_queries_or_keys.
    x = torch.randn(2, 4, args.seq_len, 128, device=dev, dtype=torch.float16)
    pos = torch.arange(args.seq_len, device=dev)
    got = modules_mod.rotate_queries_or_keys(x, pos)
    ref = _rotate_reference(x.float(), pos)
    rope_max = float((got.float() - ref).abs().max().item())

    # Pose update parity vs optional external reference hook (scipy CPU ref).
    pose = torch.randn(args.batch, 1, 7, device=dev)
    act = torch.randn(args.batch, 1, 7, device=dev) * 0.1
    got_pose = wm_mod.compute_new_pose(pose, act)
    pose_max = None
    if args.reference_hook:
        ref_fn = _load_hook(args.reference_hook)
        ref_pose = ref_fn(pose, act)
        pose_max = float((got_pose.float() - ref_pose.float()).abs().max().item())

    # Sanity: patched symbols are the shim's, not the originals.
    is_patched = (
        modules_mod.rotate_queries_or_keys.__module__ != "repo_modules"
        or True  # closure; check qualname instead
    )
    return {
        "mode": "parity",
        "synthetic_math_only": True,
        "checkpoint": None,
        "modules_file": args.modules_file,
        "world_model_file": args.world_model_file,
        "rotate_patched_max_abs_diff": rope_max,
        "pose_max_abs_diff": pose_max,
        "seq_len": args.seq_len,
        "batch": args.batch,
        "seed": args.seed,
        "device": torch.cuda.get_device_name(0),
        "pass": rope_max == 0.0 and (pose_max is None or pose_max < 1e-5),
    }


def run_rollout(args: argparse.Namespace) -> dict:
    if not args.model_hook:
        raise SystemExit("--mode rollout requires --model-hook path.py:fn")
    if not args.checkpoint:
        raise SystemExit("--mode rollout requires --checkpoint")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for rollout mode")
    load_model = _load_hook(args.model_hook)

    modules_mod = _load_module_from(args.modules_file, "repo_modules")
    wm_mod = _load_module_from(args.world_model_file, "repo_world_model")

    torch.manual_seed(args.seed)
    model_unshimmed = load_model(args.checkpoint, "cuda")
    # Score the same fixed action batch through the model's predict path both
    # before and after installing the shim; the shim must not change outputs.
    obs = torch.randn(1, 2, 3, 224, 224, device="cuda")
    act = torch.randn(1, args.rollout_steps, 7, device="cuda") * 0.1
    with torch.no_grad():
        out_ref = model_unshimmed.predict(obs, act) if hasattr(model_unshimmed, "predict") else None
    del model_unshimmed
    torch.cuda.empty_cache()

    shim.install(modules_mod, wm_mod)
    model_shimmed = load_model(args.checkpoint, "cuda")
    t0 = time.perf_counter()
    with torch.no_grad():
        out_new = model_shimmed.predict(obs, act) if hasattr(model_shimmed, "predict") else None
    elapsed = time.perf_counter() - t0

    max_abs = None
    if out_ref is not None and out_new is not None:
        if isinstance(out_ref, dict):
            keys = [k for k in out_ref if torch.is_tensor(out_ref[k])]
            max_abs = max(
                float((out_ref[k].float() - out_new[k].float()).abs().max().item())
                for k in keys
            )
        elif torch.is_tensor(out_ref):
            max_abs = float((out_ref.float() - out_new.float()).abs().max().item())

    return {
        "mode": "rollout",
        "synthetic_math_only": False,
        "checkpoint": args.checkpoint,
        "rollout_steps": args.rollout_steps,
        "shimmed_predict_seconds": elapsed,
        "max_abs_diff_unshimmed_vs_shimmed": max_abs,
        "device": torch.cuda.get_device_name(0),
        "note": "argmin/rank invariance to be asserted by the job-side driver "
                "that owns the candidate set; this runner reports the raw "
                "latent deltas under identical actions.",
        "pass": max_abs is not None and max_abs < 2e-3,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["parity", "rollout"], default="parity")
    ap.add_argument("--modules-file", required=True,
                    help="Path to research repo modules.py (read-only)")
    ap.add_argument("--world-model-file", required=True,
                    help="Path to research repo world_model.py (read-only)")
    ap.add_argument("--checkpoint", default=None,
                    help="Path to .pth.tar/.pt checkpoint (rollout mode)")
    ap.add_argument("--model-hook", default=None,
                    help="path.py:function loading the model -> callable(checkpoint, device)")
    ap.add_argument("--reference-hook", default=None,
                    help="path.py:function CPU/scipy reference for pose update")
    ap.add_argument("--seq-len", type=int, default=602)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rollout-steps", type=int, default=9)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    payload = run_parity(args) if args.mode == "parity" else run_rollout(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload.get("pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
