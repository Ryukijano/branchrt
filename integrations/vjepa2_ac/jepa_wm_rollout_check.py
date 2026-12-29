#!/usr/bin/env python3
"""Real-weight rollout verification for facebook/jepa-wms (jepa_wm_droid.pth.tar).

Exact predictor architecture verified against ``jepa_wm_droid_inspect.json``:
  - 12 AdaLN-Zero blocks (``predictor_blocks.0..11``), ``228,835,328`` parameters (176 tensors)
  - ``predictor_embed``: Linear(1024 -> 1024)
  - ``action_encoder``: Linear(7 -> 1024)
  - ``predictor_blocks.{i}``: norm1, attn.{qkv,proj}, norm2, mlp.{fc1,fc2},
    adaLN_modulation.1 (SiLU -> Linear(1024 -> 6144))
  - ``predictor_norm``: LayerNorm(1024)
  - ``predictor_proj``: Linear(1024 -> 1024)

Checks:
  (a) Numerical determinism: identical branch inputs produce bitwise-equal
      trajectories; divergent actions produce distinct predicted latents.
  (b) Decision invariance: bf16 vs fp32 top-1 action match and elite overlap
      under L1 and L2 latent goal scoring.
  (c) Memory guard: checks ``MemAvailable >= 25.0 GiB`` before GPU allocation,
      and skips cleanly with structured JSON if the checkpoint is missing.
  (d) ``--self-test``: CPU synthetic-weight check verifying exact 176-key /
      228.835M-param parity with ``jepa_wm_droid_inspect.json`` plus full
      determinism and bf16-vs-fp32 decision-invariance metrics.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_CKPT_REL = (
    "~/.cache/huggingface/hub/models--facebook--jepa-wms/snapshots/"
    "9b9c41ef249466630dbf1a20e78391865d07b3b9/jepa_wm_droid.pth.tar"
)
DEFAULT_CKPT_GLOB = "~/.cache/huggingface/hub/models--facebook--jepa-wms/snapshots/*/jepa_wm_droid.pth.tar"
MIN_MEM_AVAILABLE_GIB = 25.0
EXPECTED_NUM_TENSORS = 176
EXPECTED_NUM_PARAMS = 228_835_328


def get_mem_available_gib() -> float:
    """Returns host MemAvailable in GiB on Linux, or -1.0 when unavailable."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 ** 2)
    except OSError:
        pass
    return -1.0


def resolve_checkpoint_path(explicit_ckpt: Optional[str]) -> Path:
    """Resolves checkpoint path or discovers cached snapshot under HF hub."""
    if explicit_ckpt:
        return Path(os.path.expanduser(explicit_ckpt))
    default_p = Path(os.path.expanduser(DEFAULT_CKPT_REL))
    if default_p.exists():
        return default_p
    matches = sorted(glob.glob(os.path.expanduser(DEFAULT_CKPT_GLOB)))
    if matches:
        return Path(matches[0])
    return default_p


def strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Strips DDP ``module.`` prefix from checkpoint state_dict keys."""
    return {
        (k[len("module.") :] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }


class JepaWmAttention(nn.Module):
    """Multi-head self-attention matching ``attn.qkv`` and ``attn.proj`` keys."""

    def __init__(self, dim: int = 1024, num_heads: int = 16) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.proj(out)


class JepaWmMlp(nn.Module):
    """Two-layer GELU MLP matching ``mlp.fc1`` and ``mlp.fc2`` keys."""

    def __init__(self, dim: int = 1024, hidden_dim: int = 4096) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class JepaWmDroidBlock(nn.Module):
    """AdaLN-Zero predictor block matching ``predictor_blocks.{i}`` keys."""

    def __init__(self, dim: int = 1024, num_heads: int = 16, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = JepaWmAttention(dim=dim, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = JepaWmMlp(dim=dim, hidden_dim=int(dim * mlp_ratio))
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim, bias=True),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # cond shape: [B, 1, D] (broadcast across all patch tokens of branch b)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(cond).chunk(6, dim=-1)
        )
        h_attn = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        x = x + gate_msa * self.attn(h_attn)
        h_mlp = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
        x = x + gate_mlp * self.mlp(h_mlp)
        return x


class JepaWmDroidPredictor(nn.Module):
    """12-block AdaLN-Zero predictor matching ``jepa_wm_droid.pth.tar``."""

    def __init__(
        self,
        encoder_embed_dim: int = 1024,
        predictor_embed_dim: int = 1024,
        action_dim: int = 7,
        depth: int = 12,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.encoder_embed_dim = encoder_embed_dim
        self.predictor_embed_dim = predictor_embed_dim
        self.action_dim = action_dim
        self.depth = depth
        self.num_heads = num_heads

        self.predictor_embed = nn.Linear(encoder_embed_dim, predictor_embed_dim, bias=True)
        self.action_encoder = nn.Linear(action_dim, predictor_embed_dim, bias=True)
        self.predictor_blocks = nn.ModuleList(
            [
                JepaWmDroidBlock(
                    dim=predictor_embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(depth)
            ]
        )
        self.predictor_norm = nn.LayerNorm(predictor_embed_dim)
        self.predictor_proj = nn.Linear(predictor_embed_dim, encoder_embed_dim, bias=True)

    def encode_root(self, obs_patches: torch.Tensor) -> torch.Tensor:
        """Validates and normalizes a read-only root visual latent tensor ``[1, N, D]``."""
        if obs_patches.ndim != 3 or obs_patches.shape[0] != 1:
            raise ValueError(
                f"obs_patches must have shape [1, N_patches, {self.encoder_embed_dim}], "
                f"got {tuple(obs_patches.shape)}"
            )
        if obs_patches.shape[2] != self.encoder_embed_dim:
            raise ValueError(
                f"obs_patches dim {obs_patches.shape[2]} != encoder_embed_dim {self.encoder_embed_dim}"
            )
        return obs_patches.detach()

    def step(self, z_patches: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Advances one latent step ``[B, N, D]`` under branch actions ``[B, 7]``."""
        x = self.predictor_embed(z_patches)
        cond = self.action_encoder(action).unsqueeze(1)
        for blk in self.predictor_blocks:
            x = blk(x, cond)
        return self.predictor_proj(self.predictor_norm(x))

    def rollout(self, obs_patches: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Runs a batched ``B``-branch horizon ``H`` rollout.

        Args:
            obs_patches: Shared visual latent patches ``[1, N_patches, D]``.
            actions: Candidate action trajectories ``[B, H, action_dim]``.

        Returns:
            Predicted visual latent trajectory ``[B, H, N_patches, D]``.
        """
        root = self.encode_root(obs_patches)
        if actions.ndim != 3 or actions.shape[2] != self.action_dim:
            raise ValueError(
                f"actions must have shape [B, H, {self.action_dim}], got {tuple(actions.shape)}"
            )
        bsz, horizon, _ = actions.shape
        z = root.expand(bsz, -1, -1).contiguous()
        preds: List[torch.Tensor] = []
        for h in range(horizon):
            z = self.step(z, actions[:, h, :])
            preds.append(z)
        return torch.stack(preds, dim=1)


def load_jepa_wm_predictor(
    ckpt_path: Path,
    *,
    num_heads: int = 16,
    strict: bool = True,
) -> Tuple[JepaWmDroidPredictor, Dict[str, Any]]:
    """Loads ``predictor`` weights from ``jepa_wm_droid.pth.tar`` safely on CPU."""
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if not isinstance(raw, dict) or "predictor" not in raw:
        raise KeyError(f"checkpoint {ckpt_path} does not contain top-level 'predictor' dict")
    pred_sd = strip_module_prefix(raw["predictor"])
    model = JepaWmDroidPredictor(num_heads=num_heads)
    missing, unexpected = model.load_state_dict(pred_sd, strict=strict)
    if missing or unexpected:
        raise RuntimeError(
            f"state_dict mismatch: missing={missing}, unexpected={unexpected}"
        )
    meta = {
        "epoch": raw.get("epoch"),
        "top_level_keys": list(raw.keys()),
        "num_tensors": len(pred_sd),
        "total_params": sum(p.numel() for p in model.parameters()),
    }
    return model, meta


def verify_state_dict_against_inspect_json(
    model: JepaWmDroidPredictor,
    inspect_json_path: Path,
) -> Dict[str, Any]:
    """Verifies exact key names, shapes, and parameter count against inspect JSON."""
    if not inspect_json_path.exists():
        return {"verified": False, "reason": f"inspect JSON not found at {inspect_json_path}"}
    data = json.loads(inspect_json_path.read_text(encoding="utf-8"))
    pred_info = data["tensor_subdicts"]["predictor"]
    expected = {
        (t["key"][len("module.") :] if t["key"].startswith("module.") else t["key"]): t["shape"]
        for t in pred_info["all_tensor_keys_shapes"]
    }
    actual = {k: list(v.shape) for k, v in model.state_dict().items()}
    missing = sorted(set(expected.keys()) - set(actual.keys()))
    unexpected = sorted(set(actual.keys()) - set(expected.keys()))
    shape_mismatches = {
        k: {"expected": expected[k], "actual": actual[k]}
        for k in sorted(set(expected.keys()) & set(actual.keys()))
        if expected[k] != actual[k]
    }
    actual_params = sum(p.numel() for p in model.parameters())
    expected_params = int(pred_info["total_params"])
    ok = (
        not missing
        and not unexpected
        and not shape_mismatches
        and len(actual) == len(expected)
        and actual_params == expected_params
    )
    return {
        "verified": ok,
        "inspect_json_path": str(inspect_json_path),
        "expected_num_tensors": len(expected),
        "actual_num_tensors": len(actual),
        "expected_total_params": expected_params,
        "actual_total_params": actual_params,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "shape_mismatches": shape_mismatches,
    }


def score_branches(
    pred_final: torch.Tensor,
    goal_patches: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Computes negative L1 and L2 distances in FP32 (higher score = closer to goal)."""
    diff = pred_final.float() - goal_patches.float()
    neg_l1 = -diff.abs().mean(dim=(-2, -1))
    neg_l2 = -(diff.pow(2).mean(dim=(-2, -1)).sqrt())
    return {"l1": neg_l1, "l2": neg_l2}


def rank_scores_deterministic(scores: torch.Tensor, top_k: int) -> List[int]:
    """Ranks candidate indices by descending FP32 score with lowest-index tie-break."""
    indexed = [(-float(scores[i].item()), i) for i in range(scores.shape[0])]
    indexed.sort()
    return [idx for _, idx in indexed[:top_k]]


def compare_decision_invariance(
    pred_fp32: torch.Tensor,
    pred_bf16: torch.Tensor,
    goal_patches: torch.Tensor,
    top_k: int,
) -> Dict[str, Any]:
    """Computes top-1 match and elite overlap for L1 & L2 goal scoring."""
    scores_fp32 = score_branches(pred_fp32, goal_patches)
    scores_bf16 = score_branches(pred_bf16, goal_patches)
    k = max(1, min(top_k, int(pred_fp32.shape[0])))

    metrics: Dict[str, Any] = {
        "top_k": k,
        "num_branches": int(pred_fp32.shape[0]),
        "latent_max_abs_diff": float((pred_fp32.float() - pred_bf16.float()).abs().max().item()),
        "latent_mean_abs_diff": float((pred_fp32.float() - pred_bf16.float()).abs().mean().item()),
    }
    for metric_name in ("l1", "l2"):
        r32 = rank_scores_deterministic(scores_fp32[metric_name], k)
        r16 = rank_scores_deterministic(scores_bf16[metric_name], k)
        overlap = len(set(r32) & set(r16))
        metrics[metric_name] = {
            "fp32_top1_idx": r32[0],
            "bf16_top1_idx": r16[0],
            "top1_match": r32[0] == r16[0],
            "fp32_elite": r32,
            "bf16_elite": r16,
            "elite_overlap_count": overlap,
            "elite_overlap_ratio": round(overlap / float(k), 4),
            "score_max_abs_diff": float(
                (scores_fp32[metric_name] - scores_bf16[metric_name]).abs().max().item()
            ),
        }
    return metrics


def _make_synthetic_goal_and_actions(
    model_fp32: JepaWmDroidPredictor,
    obs_fp32: torch.Tensor,
    *,
    num_branches: int,
    horizon: int,
    device: torch.device,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Builds candidate actions [B, H, 7] with branches 0 & 1 identical and well-spread costs.

    Branch 0 and branch 1 share the exact same action sequence so determinism can
    be verified directly on real trajectories. Branch 2 uses a distinct action
    targeting the synthetic goal so top-1 / elite ranking is well-conditioned.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    actions = torch.randn(num_branches, horizon, 7, generator=gen, dtype=torch.float32) * 0.35
    actions[1] = actions[0].clone()
    if num_branches >= 3:
        actions[2] = torch.linspace(0.2, 0.8, horizon * 7, dtype=torch.float32).view(horizon, 7)
    actions = actions.to(device=device)
    with torch.inference_mode():
        # Target latent produced by a specific reference action (branch 2 if B>=3 else 0)
        # so bf16 vs fp32 ranking has a clear non-degenerate optimum and elite ordering.
        target_idx = 2 if num_branches >= 3 else 0
        target_traj = model_fp32.rollout(obs_fp32, actions[target_idx : target_idx + 1])
        goal_patches = target_traj[:, -1].detach().clone()
    return actions, goal_patches


def run_verification(
    model_fp32: JepaWmDroidPredictor,
    *,
    device: torch.device,
    num_branches: int,
    horizon: int,
    num_patches: int,
    top_k: int,
    dtype_mode: str,
    seed: int,
    source_meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Executes determinism and bf16-vs-fp32 decision-invariance checks."""
    gen = torch.Generator(device="cpu").manual_seed(seed + 101)
    obs_fp32 = torch.randn(1, num_patches, model_fp32.encoder_embed_dim, generator=gen, dtype=torch.float32).to(device)

    model_fp32 = model_fp32.to(device=device, dtype=torch.float32).eval()
    actions_fp32, goal_fp32 = _make_synthetic_goal_and_actions(
        model_fp32,
        obs_fp32,
        num_branches=num_branches,
        horizon=horizon,
        device=device,
        seed=seed,
    )

    with torch.inference_mode():
        traj_fp32_a = model_fp32.rollout(obs_fp32, actions_fp32)
        traj_fp32_b = model_fp32.rollout(obs_fp32, actions_fp32)
        single0_fp32 = model_fp32.rollout(obs_fp32, actions_fp32[0:1]) if num_branches >= 2 else None
        single1_fp32 = model_fp32.rollout(obs_fp32, actions_fp32[1:2]) if num_branches >= 2 else None

    det_fp32 = {
        "repeat_rollout_bitwise_equal": bool(torch.equal(traj_fp32_a, traj_fp32_b)),
        "single_branch_identical_actions_bitwise_equal": (
            bool(torch.equal(single0_fp32, single1_fp32)) if single0_fp32 is not None else True
        ),
        "batched_identical_branch_0_vs_1_bitwise_equal": (
            bool(torch.equal(traj_fp32_a[0], traj_fp32_a[1])) if num_branches >= 2 else True
        ),
        "batched_identical_branch_0_vs_1_max_abs_diff": (
            float((traj_fp32_a[0] - traj_fp32_a[1]).abs().max().item()) if num_branches >= 2 else 0.0
        ),
        "divergent_branch_0_vs_2_max_abs_diff": (
            float((traj_fp32_a[0] - traj_fp32_a[2]).abs().max().item()) if num_branches >= 3 else None
        ),
    }

    report: Dict[str, Any] = {
        "status": "ok",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(device),
        "dtype_mode": dtype_mode,
        "num_branches": num_branches,
        "horizon": horizon,
        "num_patches": num_patches,
        "source": source_meta,
        "determinism_fp32": det_fp32,
    }

    if dtype_mode in ("bf16", "both"):
        model_bf16 = model_fp32.to(dtype=torch.bfloat16)
        obs_bf16 = obs_fp32.to(dtype=torch.bfloat16)
        actions_bf16 = actions_fp32.to(dtype=torch.bfloat16)
        with torch.inference_mode():
            traj_bf16_a = model_bf16.rollout(obs_bf16, actions_bf16)
            traj_bf16_b = model_bf16.rollout(obs_bf16, actions_bf16)
            single0_bf16 = model_bf16.rollout(obs_bf16, actions_bf16[0:1]) if num_branches >= 2 else None
            single1_bf16 = model_bf16.rollout(obs_bf16, actions_bf16[1:2]) if num_branches >= 2 else None

        report["determinism_bf16"] = {
            "repeat_rollout_bitwise_equal": bool(torch.equal(traj_bf16_a, traj_bf16_b)),
            "single_branch_identical_actions_bitwise_equal": (
                bool(torch.equal(single0_bf16, single1_bf16)) if single0_bf16 is not None else True
            ),
            "batched_identical_branch_0_vs_1_bitwise_equal": (
                bool(torch.equal(traj_bf16_a[0], traj_bf16_a[1])) if num_branches >= 2 else True
            ),
            "batched_identical_branch_0_vs_1_max_abs_diff": (
                float((traj_bf16_a[0] - traj_bf16_a[1]).abs().max().item()) if num_branches >= 2 else 0.0
            ),
            "divergent_branch_0_vs_2_max_abs_diff": (
                float((traj_bf16_a[0] - traj_bf16_a[2]).abs().max().item()) if num_branches >= 3 else None
            ),
        }
        report["decision_invariance_bf16_vs_fp32"] = compare_decision_invariance(
            traj_fp32_a[:, -1],
            traj_bf16_a[:, -1],
            goal_fp32,
            top_k=top_k,
        )

    return report


def _write_json_out(report: Dict[str, Any], out_path: Optional[str]) -> None:
    text = json.dumps(report, indent=2)
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
    print(text)


def run_self_test(args: argparse.Namespace) -> int:
    """CPU synthetic-weight self-test verifying exact key parity and rollout checks."""
    torch.manual_seed(args.seed)
    model = JepaWmDroidPredictor(num_heads=args.num_heads)
    inspect_p = Path(__file__).resolve().parent / "jepa_wm_droid_inspect.json"
    key_check = verify_state_dict_against_inspect_json(model, inspect_p)
    if key_check.get("verified") is False and inspect_p.exists():
        raise AssertionError(f"Key check failed: {key_check}")
    assert len(model.state_dict()) == EXPECTED_NUM_TENSORS
    assert sum(p.numel() for p in model.parameters()) == EXPECTED_NUM_PARAMS

    # Exercise DDP 'module.' state_dict round-trip via strict load on exact keys.
    ddp_sd = {f"module.{k}": v for k, v in model.state_dict().items()}
    missing, unexpected = model.load_state_dict(strip_module_prefix(ddp_sd), strict=True)
    assert not missing and not unexpected

    branches = args.branches if args.branches is not None else 4
    horizon = args.horizon if args.horizon is not None else 2
    num_patches = args.num_patches if args.num_patches is not None else 8
    report = run_verification(
        model,
        device=torch.device("cpu"),
        num_branches=branches,
        horizon=horizon,
        num_patches=num_patches,
        top_k=args.top_k,
        dtype_mode="both",
        seed=args.seed,
        source_meta={
            "mode": "self_test_synthetic_weights",
            "inspect_json_parity": key_check,
            "num_tensors": EXPECTED_NUM_TENSORS,
            "total_params": EXPECTED_NUM_PARAMS,
        },
    )

    det32 = report["determinism_fp32"]
    det16 = report["determinism_bf16"]
    assert det32["repeat_rollout_bitwise_equal"]
    assert det32["single_branch_identical_actions_bitwise_equal"]
    assert det32["batched_identical_branch_0_vs_1_max_abs_diff"] < 1e-5
    assert det16["repeat_rollout_bitwise_equal"]
    assert det16["single_branch_identical_actions_bitwise_equal"]
    assert det16["batched_identical_branch_0_vs_1_max_abs_diff"] < 1e-2
    if branches >= 3:
        assert det32["divergent_branch_0_vs_2_max_abs_diff"] > 1e-3
        assert det16["divergent_branch_0_vs_2_max_abs_diff"] > 1e-3
    inv = report["decision_invariance_bf16_vs_fp32"]
    assert inv["l1"]["top1_match"] is True
    assert inv["l2"]["top1_match"] is True

    _write_json_out(report, args.out)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Real-weight rollout verification for jepa_wm_droid.pth.tar")
    ap.add_argument("--ckpt", default=None, help="Path to jepa_wm_droid.pth.tar")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--dtype", default="both", choices=("bf16", "fp32", "both"))
    ap.add_argument("--branches", type=int, default=None, help="Candidate branches B (default 8 real, 4 self-test)")
    ap.add_argument("--horizon", type=int, default=None, help="Rollout horizon H (default 3 real, 2 self-test)")
    ap.add_argument("--num-patches", type=int, default=None, help="Visual patches per frame (default 256 real, 8 self-test)")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--num-heads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--self-test", action="store_true", help="Run CPU synthetic-weight contract & rollout self-test")
    ap.add_argument("--out", default=None, help="Optional JSON output file path")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test(args)

    ckpt_path = resolve_checkpoint_path(args.ckpt)
    mem_avail = get_mem_available_gib()
    if not ckpt_path.exists():
        _write_json_out(
            {
                "status": "skipped_missing_checkpoint",
                "checkpoint_path": str(ckpt_path),
                "cuda_available": torch.cuda.is_available(),
                "mem_available_gib": round(mem_avail, 2) if mem_avail > 0 else None,
                "reason": "jepa_wm_droid.pth.tar not found locally; run on Spark/GPU host or pass --self-test.",
            },
            args.out,
        )
        return 0

    want_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    if want_cuda:
        if not torch.cuda.is_available():
            _write_json_out(
                {
                    "status": "skipped_cuda_unavailable",
                    "checkpoint_path": str(ckpt_path),
                    "reason": "--device=cuda requested but torch.cuda.is_available() is False.",
                },
                args.out,
            )
            return 0
        if mem_avail > 0 and mem_avail < MIN_MEM_AVAILABLE_GIB:
            _write_json_out(
                {
                    "status": "skipped_low_mem_available",
                    "checkpoint_path": str(ckpt_path),
                    "mem_available_gib": round(mem_avail, 2),
                    "min_required_gib": MIN_MEM_AVAILABLE_GIB,
                    "reason": f"MemAvailable={mem_avail:.2f} GiB < {MIN_MEM_AVAILABLE_GIB} GiB safety guard.",
                },
                args.out,
            )
            return 0
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    model, meta = load_jepa_wm_predictor(ckpt_path, num_heads=args.num_heads, strict=True)
    inspect_p = Path(__file__).resolve().parent / "jepa_wm_droid_inspect.json"
    meta["checkpoint_path"] = str(ckpt_path)
    meta["mem_available_gib"] = round(mem_avail, 2) if mem_avail > 0 else None
    meta["inspect_json_parity"] = verify_state_dict_against_inspect_json(model, inspect_p)

    branches = args.branches if args.branches is not None else 8
    horizon = args.horizon if args.horizon is not None else 3
    num_patches = args.num_patches if args.num_patches is not None else 256
    report = run_verification(
        model,
        device=device,
        num_branches=branches,
        horizon=horizon,
        num_patches=num_patches,
        top_k=args.top_k,
        dtype_mode=args.dtype,
        seed=args.seed,
        source_meta=meta,
    )
    _write_json_out(report, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
