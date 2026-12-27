"""Reference math for BranchRT fused axial RoPE + ring KV append."""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch


def apply_rope_pairs(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """x: [..., N, D], cos/sin: [N, D], bias: optional [B, N, D]."""
    xf = x.float()
    if bias is not None:
        xf = xf + bias.float()[:, None, :, :]
    if xf.ndim == 4:
        c = cos.float()[None, None, :, :]
        s = sin.float()[None, None, :, :]
    else:
        c = cos.float()[None, :, :]
        s = sin.float()[None, :, :]
    y = xf.unflatten(-1, (-1, 2))
    x0, x1 = y.unbind(dim=-1)
    y0 = x0 * c[..., ::2] - x1 * s[..., ::2]
    y1 = x1 * c[..., ::2] + x0 * s[..., ::2]
    out = torch.stack([y0, y1], dim=-1).flatten(-2)
    return out.to(x.dtype)


def fused_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k: torch.Tensor,
    sin_k: torch.Tensor,
    bias_q: Optional[torch.Tensor] = None,
    bias_k: Optional[torch.Tensor] = None,
    cache: Optional[torch.Tensor] = None,
    ring_pos: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """q [B,Hq,Nq,D], k [B,Hkv,Nk,D], cache [B,Hkv,T,S,D]."""
    qo = apply_rope_pairs(q, cos_q, sin_q, bias_q)
    ko = apply_rope_pairs(k, cos_k, sin_k, bias_k)
    c_out = cache
    if cache is not None:
        b_sz, hkv, nk, d = k.shape
        s = cache.shape[3]
        t_cache = cache.shape[2]
        assert nk % s == 0
        t_new = nk // s
        c_out = cache.clone()
        for b in range(b_sz):
            rp = int(ring_pos[b]) if ring_pos is not None else 0
            if rp < 0:
                continue
            for fr in range(t_new):
                slot = (rp + fr) % t_cache
                c_out[b, :, slot] = ko[b, :, fr * s : (fr + 1) * s]
    return qo, ko, c_out
