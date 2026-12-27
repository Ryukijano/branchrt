"""Reference autograd for the identity K1 gather/scatter contract.

The CUDA/Rust K1 v0.1 kernels implement the forward map only. This module
defines the exact linear forward and its inverse scatter-add backward so the
BranchRT publication-gate gradcheck can run in float64 without modifying the
research repositories.
"""
from __future__ import annotations

import torch


def _active_ops(src_slot, dst_slot, src_t, dst_t):
    has_t = src_t is not None and dst_t is not None
    out = []
    for i in range(src_slot.numel()):
        ss, ds = int(src_slot[i]), int(dst_slot[i])
        if ss == -1 or ds == -1:
            continue
        if has_t:
            st, dt = int(src_t[i]), int(dst_t[i])
            if st == -1 or dt == -1:
                continue
            out.append((i, ss, ds, st, dt))
        else:
            out.append((i, ss, ds, None, None))
    return out


class K1IdentityAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src, src_slot, dst_slot, src_t, dst_t, dst_shape):
        ctx.src_shape = tuple(src.shape)
        ctx.save_for_backward(src_slot, dst_slot, src_t, dst_t)
        ctx.active = _active_ops(src_slot, dst_slot, src_t, dst_t)
        dst = torch.zeros(dst_shape, dtype=src.dtype, device=src.device)
        for _, ss, ds, st, dt in ctx.active:
            if st is None:
                dst[:, ds, :, :, :, :] = src[:, ss, :, :, :, :]
            else:
                dst[:, ds, :, dt, :, :] = src[:, ss, :, st, :, :]
        return dst

    @staticmethod
    def backward(ctx, grad_dst):
        src_slot, dst_slot, src_t, dst_t = ctx.saved_tensors
        grad_src = torch.zeros(ctx.src_shape, dtype=grad_dst.dtype, device=grad_dst.device)
        for _, ss, ds, st, dt in ctx.active:
            if st is None:
                grad_src[:, ss, :, :, :, :] += grad_dst[:, ds, :, :, :, :]
            else:
                grad_src[:, ss, :, st, :, :] += grad_dst[:, ds, :, dt, :, :]
        return grad_src, None, None, None, None, None


def k1_identity_fp64(src, src_slot, dst_slot, src_t, dst_t, dst_shape):
    return K1IdentityAutograd.apply(src, src_slot, dst_slot, src_t, dst_t, dst_shape)
