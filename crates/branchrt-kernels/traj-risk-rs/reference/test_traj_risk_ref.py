from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from traj_risk_ref import latent_goal_score_ref


@pytest.mark.parametrize("metric", ["l1", "l2", "cosine"])
def test_ref_shapes_and_mask(metric):
    torch.manual_seed(0)
    z = torch.randn(2, 3, 2, 4, 5)
    g = torch.randn(2, 4, 5)
    w = torch.tensor([1.0, 0.5])
    vl = torch.tensor([2, 1], dtype=torch.int32)
    s, st = latent_goal_score_ref(z, g, w, metric=metric, gamma=0.9, valid_len=vl)
    assert s.shape == (2,) and st.shape == (2, 3, 2)
    assert torch.isfinite(s).all()
    assert torch.all(st[1, 1:] == 0)


def test_ref_nan_masked_vs_valid():
    z = torch.randn(1, 2, 1, 2, 2)
    g = torch.randn(1, 2, 2)
    w = torch.tensor([1.0])
    vl = torch.tensor([1], dtype=torch.int32)
    z[0, 1, 0, 0, 0] = float("nan")  # masked out
    s, _ = latent_goal_score_ref(z, g, w, "l1", valid_len=vl)
    assert torch.isfinite(s).all()
    z2 = z.clone(); z2[0, 0, 0, 0, 0] = float("nan")
    s2, _ = latent_goal_score_ref(z2, g, w, "l1", valid_len=vl)
    assert torch.isnan(s2).all()
