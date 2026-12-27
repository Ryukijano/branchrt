from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from axial_rope_kv_ref import fused_ref


def _make_case(B=2, Hq=2, Hkv=2, Nq=6, Nk=6, D=8, T=3, S=3, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, Hq, Nq, D, generator=g).to(dtype)
    k = torch.randn(B, Hkv, Nk, D, generator=g).to(dtype)
    cq = torch.randn(Nq, D, generator=g).to(dtype)
    sq = torch.randn(Nq, D, generator=g).to(dtype)
    ck = torch.randn(Nk, D, generator=g).to(dtype)
    sk = torch.randn(Nk, D, generator=g).to(dtype)
    cache = torch.zeros(B, Hkv, T, S, D, dtype=dtype)
    rp = torch.tensor([T - 1, 0], dtype=torch.int32)[:B]
    return q, k, cq, sq, ck, sk, cache, rp


def test_fused_ref_shapes_and_ring_wrap():
    q, k, cq, sq, ck, sk, cache, rp = _make_case()
    qo, ko, co = fused_ref(q, k, cq, sq, ck, sk, cache=cache, ring_pos=rp)
    assert qo.shape == q.shape and ko.shape == k.shape
    # batch 0 starts at slot T-1, writes frames 0..T-1 wrapping
    for fr in range(2):
        slot = (int(rp[0]) + fr) % 3
        assert torch.equal(co[0, :, slot], ko[0, :, fr * 3 : (fr + 1) * 3])
    assert torch.equal(cache, torch.zeros_like(cache))  # input not mutated


def test_fused_ref_bias_and_dtypes():
    for dt in (torch.float16, torch.bfloat16):
        q, k, cq, sq, ck, sk, cache, rp = _make_case(dtype=dt, seed=3)
        bq = torch.randn(2, 6, 8).to(dt)
        bk = torch.randn(2, 6,8).to(dt)
        qo, ko, co = fused_ref(q, k, cq, sq, ck, sk, bq, bk, cache, rp)
        assert qo.dtype == dt and ko.dtype == dt and co.dtype == dt
        assert torch.isfinite(qo.float()).all()
