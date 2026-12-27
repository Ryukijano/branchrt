"""FP32 reference for BranchRT K2 Mode A latent goal-distance scoring."""
from __future__ import annotations

from typing import Optional, Tuple

import torch


def latent_goal_score_ref(
    z: torch.Tensor,
    goal: torch.Tensor,
    weights: torch.Tensor,
    metric: str = "l1",
    gamma: float = 1.0,
    valid_len: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """z [B,T,V,P,D] -> score [B] fp32, step_dist [B,T,V] fp32."""
    b_sz, t_len, v_cnt, p_cnt, d_cnt = z.shape
    if goal.ndim == 3:
        g = goal[None, :, :, :]  # [1,V,P,D]
    else:
        g = goal
    zf = z.float()
    gf = g.float()
    if gf.shape[0] == 1 and b_sz > 1:
        gf = gf.expand(b_sz, -1, -1, -1)
    w = weights.float()
    step = torch.zeros((b_sz, t_len, v_cnt), dtype=torch.float32, device=z.device)
    limit = valid_len.to(torch.long) if valid_len is not None else None
    for b in range(b_sz):
        lim = int(limit[b].item()) if limit is not None else t_len
        for t in range(min(lim, t_len)):
            for v in range(v_cnt):
                x = zf[b, t, v]
                gg = gf[b, v]
                if metric == "l1":
                    d = -(x - gg).abs().mean()
                elif metric == "l2":
                    d = -((x - gg) ** 2).mean()
                elif metric == "cosine":
                    dot = (x * gg).sum(dim=-1)
                    denom = torch.clamp(x.norm(dim=-1) * gg.norm(dim=-1), min=eps)
                    d = (dot / denom).mean()
                else:
                    raise ValueError(metric)
                step[b, t, v] = d
    score = torch.zeros((b_sz,), dtype=torch.float32, device=z.device)
    gp = 1.0
    for t in range(t_len):
        sv = (step[:, t, :] * w[None, :]).sum(dim=-1)
        score = score + gp * sv
        gp *= gamma
    return score, step
