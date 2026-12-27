from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from k1_autograd import k1_identity_fp64


@pytest.mark.parametrize("use_t", [False, True])
def test_identity_inverse_scatter_add_gradcheck(use_t: bool) -> None:
    torch.manual_seed(7)
    src_shape = (2, 4, 2, 3, 2, 4)
    dst_shape = (2, 5, 2, 3, 2, 4)
    src = torch.randn(src_shape, dtype=torch.float64, requires_grad=True)
    src_slot = torch.tensor([0, 3, -1, 1, 2], dtype=torch.int64)
    dst_slot = torch.tensor([4, 2, 1, 0, 3], dtype=torch.int64)
    src_t = torch.tensor([0, 2, 1, 1, 2], dtype=torch.int64) if use_t else None
    dst_t = torch.tensor([2, 0, 0, 1, 1], dtype=torch.int64) if use_t else None

    def fn(x):
        return k1_identity_fp64(x, src_slot, dst_slot, src_t, dst_t, dst_shape)

    assert torch.autograd.gradcheck(fn, (src,), eps=1e-6, atol=1e-4, rtol=1e-3)
