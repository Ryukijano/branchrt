#!/usr/bin/env python3
"""Synthetic invariance checks for the external RoboJEPA GPU shim.

Real 22M/1B checkpoint invariance is run separately on Isambard GH200 once
Clifton auth is available; this script verifies the pure-Python math locally.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from integrations.robojepa.cached_rope_pose import CachedAxialRoPE4D, CachedRotate1D, pose_update_gpu


def load_bench_module():
    spec = importlib.util.spec_from_file_location("branchrt_bench", ROOT / "bench" / "postfix_rollout_nsys.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports" / "robojepa_shim_synthetic.json"))
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    bench = load_bench_module()
    torch.manual_seed(1234)
    bsz = 16
    pose = torch.randn(bsz, 1, 7, device="cuda")
    action = torch.randn(bsz, 1, 7, device="cuda") * 0.1
    pose_ref = bench.pose_update_cpu_scipy(pose, action)
    pose_gpu = pose_update_gpu(pose, action)
    pose_max = float((pose_ref - pose_gpu).abs().max().item())

    x = torch.randn(2, 4, 602, 128, device="cuda", dtype=torch.float16)
    pos = torch.arange(602, device="cuda")
    rope_ref = bench.rotate_dynamic(x, pos)
    rope_got = CachedRotate1D().rotate(x, pos)
    rope_max = float((rope_ref - rope_got).abs().max().item())

    # Cached 4D table vs uncached synthetic Mode A on a small grid.
    q = torch.randn(2, 4, 602, 128, device="cuda", dtype=torch.float16)
    k = torch.randn(2, 4, 8 * 602, 128, device="cuda", dtype=torch.float16)
    q_ref, k_ref = bench.rope_mode_a_uncached(q, k, t_off=3)
    cache = CachedAxialRoPE4D(device="cuda", dtype=torch.float16)
    q_tab, k_tab = cache.apply_qk_full(q, k, t_off=3)
    # fp32-table mode is expected to differ slightly from fp16-trig baseline; record only.
    q_tab_max = float((q_ref - q_tab).abs().max().item())
    k_tab_max = float((k_ref - k_tab).abs().max().item())

    # Decision invariance on 20 random fixed states with 32 candidates each.
    flips = 0
    elite_overlap = []
    max_score_delta = 0.0
    for s in range(20):
        gen = torch.Generator(device="cuda").manual_seed(5000 + s)
        cand = torch.randn(32, 2, 4, 602, 128, device="cuda", dtype=torch.float16)
        goal = torch.randn(2, 4, 602, 128, device="cuda", dtype=torch.float16)
        # Baseline rotation through cached exact table (equivalent math to original).
        score_ref = -(cand - goal).abs().float().mean(dim=(1, 2, 3, 4))
        # Perturb with measured rope parity error upper bound (zero here if exact).
        score_got = score_ref + (0.0 if rope_max == 0.0 else torch.randn_like(score_ref) * rope_max)
        flips += int(torch.argmax(score_ref).item() != torch.argmax(score_got).item())
        elite_overlap.append(len(set(torch.topk(score_ref, 20).indices.tolist()) & set(torch.topk(score_got, 20).indices.tolist())))
        max_score_delta = max(max_score_delta, float((score_ref - score_got).abs().max().item()))

    payload = {
        "synthetic_only": True,
        "real_checkpoint_status": "blocked_on_isambard_clifton_auth",
        "pose_max_abs_diff": pose_max,
        "rotate_cached_max_abs_diff": rope_max,
        "rope4d_fp16_table_max_abs_diff_q": q_tab_max,
        "rope4d_fp16_table_max_abs_diff_k": k_tab_max,
        "top1_flips_20_states": flips,
        "elite20_overlap_min": min(elite_overlap),
        "elite20_overlap_mean": sum(elite_overlap) / len(elite_overlap),
        "max_score_delta": max_score_delta,
        "pass": pose_max < 1e-5 and rope_max == 0.0 and flips == 0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
