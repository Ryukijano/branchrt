"""Randomized and adversarial pytest suite for kv_gather_scatter_ref.py.

Mirrors the BranchRT 7-point publication gate contract in SPEC_KV_GATHER_SCATTER.md.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kv_gather_scatter_ref import (
    kv_ring_slot_append,
    kv_slot_gather_scatter,
    validate_disjoint_destinations,
)


def _rand_tensor(shape: tuple[int, ...], dtype: torch.dtype, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=torch.float32).to(dtype=dtype)


def _make_non_contiguous_6d(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    seed: int,
    *,
    non_contig_last: bool = False,
) -> torch.Tensor:
    l, n, h, t, s, d = shape
    if non_contig_last:
        # Interleave last dim with factor 2 -> stride(-1) == 2.
        base = _rand_tensor((l, n, h, t, s, max(1, d * 2)), dtype, seed)
        return base[..., ::2]
    # Allocate transposed [L, H, N, T, D, S] and permute back -> non-contiguous outer strides.
    base = _rand_tensor((l, h, n, t, d, s), dtype, seed)
    view = base.permute(0, 2, 1, 3, 5, 4)
    assert view.shape == shape
    if view.numel() > 1 and s > 1 and d > 1:
        assert not view.is_contiguous()
    return view


# ---------------------------------------------------------------------------
# 1. Identity mode: bitwise exactness, sentinels, empty, prime & misaligned shapes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_identity_bitwise_exact_with_special_floats(
    dtype: torch.dtype, idx_dtype: torch.dtype
) -> None:
    shape_src = (2, 4, 3, 5, 7, 13)  # prime H, T, S, D
    shape_dst = (2, 5, 3, 4, 7, 13)
    src = _rand_tensor(shape_src, dtype, seed=101)
    # Inject -0.0, +0.0, subnormals, +-Inf, NaN.
    src[0, 1, 0, 2, 0, 0] = -0.0
    src[0, 1, 0, 2, 0, 1] = 0.0
    src[0, 1, 0, 2, 0, 2] = float("inf")
    src[0, 1, 0, 2, 0, 3] = float("-inf")
    src[0, 1, 0, 2, 0, 4] = float("nan")
    if dtype == torch.float32:
        src[0, 1, 0, 2, 0, 5] = 1e-42  # subnormal fp32
    elif dtype == torch.float16:
        src[0, 1, 0, 2, 0, 5] = 1e-6  # subnormal fp16

    dst_init = torch.full(shape_dst, 99.0, dtype=dtype)
    dst = dst_init.clone()

    src_slot = torch.tensor([1, 3, -1, 0, 2], dtype=idx_dtype)
    dst_slot = torch.tensor([4, 2, 1, -1, 0], dtype=idx_dtype)
    src_t = torch.tensor([2, 0, 1, 4, -1], dtype=idx_dtype)
    dst_t = torch.tensor([3, 1, 0, 2, 2], dtype=idx_dtype)

    out, sc = kv_slot_gather_scatter(src, dst, src_slot, dst_slot, src_t, dst_t, mode="identity")
    assert sc is None
    assert out is dst

    # Active ops are only i=0 (1,2 -> 4,3) and i=1 (3,0 -> 2,1).
    view_type = torch.int32 if dtype == torch.float32 else torch.int16
    assert torch.equal(
        dst[:, 4, :, 3].view(view_type), src[:, 1, :, 2].view(view_type)
    )
    assert torch.equal(
        dst[:, 2, :, 1].view(view_type), src[:, 3, :, 0].view(view_type)
    )

    # Untouched sentinel destinations remain exact fill value (99.0).
    mask = torch.ones((shape_dst[1], shape_dst[3]), dtype=torch.bool)
    mask[4, 3] = False
    mask[2, 1] = False
    for s_idx in range(shape_dst[1]):
        for t_idx in range(shape_dst[3]):
            if mask[s_idx, t_idx]:
                assert torch.equal(dst[:, s_idx, :, t_idx], dst_init[:, s_idx, :, t_idx])


def test_identity_whole_slot_copy_and_broadcast_source() -> None:
    # Fan-out: copy src slot 0 into dst slots 1, 3, 2 (disjoint destinations, shared source).
    src = _rand_tensor((3, 2, 2, 4, 5, 16), torch.float16, seed=7)
    dst = torch.zeros((3, 5, 2, 4, 5, 16), dtype=torch.float16)
    src_slot = torch.tensor([0, 0, 0], dtype=torch.int64)
    dst_slot = torch.tensor([1, 3, 2], dtype=torch.int64)

    kv_slot_gather_scatter(src, dst, src_slot, dst_slot, mode="identity")
    for d_i in (1, 2, 3):
        assert torch.equal(dst[:, d_i], src[:, 0])
    assert torch.equal(dst[:, 0], torch.zeros_like(dst[:, 0]))
    assert torch.equal(dst[:, 4], torch.zeros_like(dst[:, 4]))


def test_identity_empty_ops_and_zero_extents() -> None:
    src = _rand_tensor((2, 3, 2, 4, 5, 8), torch.float32, seed=11)
    dst = torch.full((2, 3, 2, 4, 5, 8), -7.0, dtype=torch.float32)
    empty_idx = torch.empty((0,), dtype=torch.int32)
    kv_slot_gather_scatter(src, dst, empty_idx, empty_idx, empty_idx, empty_idx)
    assert torch.equal(dst, torch.full_like(dst, -7.0))

    # Zero S dimension
    src0 = torch.empty((2, 3, 2, 4, 0, 8), dtype=torch.float32)
    dst0 = torch.empty((2, 3, 2, 4, 0, 8), dtype=torch.float32)
    kv_slot_gather_scatter(
        src0,
        dst0,
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
    )


@pytest.mark.parametrize("non_contig_last", [False, True])
def test_non_contiguous_strides_identity_and_quant(non_contig_last: bool) -> None:
    shape = (2, 4, 3, 3, 5, 16)
    src = _make_non_contiguous_6d(shape, torch.float16, seed=29, non_contig_last=non_contig_last)
    dst_id = _make_non_contiguous_6d(shape, torch.float16, seed=30, non_contig_last=non_contig_last)
    dst_id_before = dst_id.clone()

    src_slot = torch.tensor([0, 2, 3], dtype=torch.int64)
    dst_slot = torch.tensor([3, 0, 1], dtype=torch.int64)
    src_t = torch.tensor([0, 2, 1], dtype=torch.int64)
    dst_t = torch.tensor([2, 1, 0], dtype=torch.int64)

    kv_slot_gather_scatter(src, dst_id, src_slot, dst_slot, src_t, dst_t, mode="identity")
    for s_i, d_i, st_i, dt_i in zip(src_slot.tolist(), dst_slot.tolist(), src_t.tolist(), dst_t.tolist()):
        assert torch.equal(dst_id[:, d_i, :, dt_i], src[:, s_i, :, st_i])
    # Untouched slot stays unchanged.
    assert torch.equal(dst_id[:, 2], dst_id_before[:, 2])

    # Non-contiguous quant + dequant round-trip
    dst_q = _make_non_contiguous_6d(shape, torch.int8, seed=31, non_contig_last=non_contig_last)
    dst_scales = torch.zeros((2, 4, 3, 3, 5, 2), dtype=torch.float32)  # G=8
    kv_slot_gather_scatter(
        src,
        dst_q,
        src_slot,
        dst_slot,
        src_t,
        dst_t,
        mode="quant_i8_sym",
        group_size=8,
        dst_scales=dst_scales,
    )
    dst_rec = torch.zeros_like(src)
    kv_slot_gather_scatter(
        dst_q,
        dst_rec,
        dst_slot,
        src_slot,
        dst_t,
        src_t,
        mode="dequant_i8_sym",
        src_scales=dst_scales,
    )
    for s_i, st_i in zip(src_slot.tolist(), src_t.tolist()):
        orig = src[:, s_i, :, st_i].float()
        rec = dst_rec[:, s_i, :, st_i].float()
        cos = torch.nn.functional.cosine_similarity(orig.reshape(-1, 16), rec.reshape(-1, 16), dim=-1)
        assert float(cos.min()) >= 0.9995


# ---------------------------------------------------------------------------
# 2. Disjoint-destination, sentinel, bounds, and aliasing validation
# ---------------------------------------------------------------------------


def test_duplicate_destination_write_rejected() -> None:
    shape = (2, 4, 2, 3, 4, 8)
    src = _rand_tensor(shape, torch.float32, seed=1)
    dst = torch.zeros(shape, dtype=torch.float32)

    # Duplicate (dst_slot=2, dst_t=1)
    with pytest.raises(ValueError, match="Duplicate active destination write"):
        kv_slot_gather_scatter(
            src,
            dst,
            torch.tensor([0, 1]),
            torch.tensor([2, 2]),
            torch.tensor([0, 1]),
            torch.tensor([1, 1]),
        )

    # Duplicate whole-slot dst_slot=1
    with pytest.raises(ValueError, match="Duplicate active destination write"):
        kv_slot_gather_scatter(
            src,
            dst,
            torch.tensor([0, 2]),
            torch.tensor([1, 1]),
        )

    # Same dst_slot=2 with DIFFERENT dst_t (0 vs 1) MUST be allowed!
    kv_slot_gather_scatter(
        src,
        dst,
        torch.tensor([0, 1]),
        torch.tensor([2, 2]),
        torch.tensor([0, 1]),
        torch.tensor([0, 1]),
    )
    assert torch.equal(dst[:, 2, :, 0], src[:, 0, :, 0])
    assert torch.equal(dst[:, 2, :, 1], src[:, 1, :, 1])


def test_duplicate_sentinel_dst_allowed_not_rejected() -> None:
    # Multiple skipped (-1) destinations must NOT trigger duplicate-write failure.
    active = validate_disjoint_destinations(
        src_slot=torch.tensor([0, 1, -1, 2]),
        dst_slot=torch.tensor([-1, -1, 0, 0]),
        n_src_slots=3,
        n_dst_slots=3,
    )
    assert active == [3]


@pytest.mark.parametrize(
    "ss,ds,st,dt",
    [
        ([-2], [0], [0], [0]),  # invalid negative (< -1)
        ([0], [-3], [0], [0]),
        ([4], [0], [0], [0]),   # OOB >= N_src=4
        ([0], [4], [0], [0]),   # OOB >= N_dst=4
        ([0], [0], [3], [0]),   # OOB >= T=3
        ([0], [0], [0], [-2]),
    ],
)
def test_invalid_and_oob_indices_rejected(
    ss: list[int], ds: list[int], st: list[int], dt: list[int]
) -> None:
    src = torch.zeros((1, 4, 1, 3, 2, 8), dtype=torch.float32)
    dst = torch.zeros((1, 4, 1, 3, 2, 8), dtype=torch.float32)
    with pytest.raises(ValueError):
        kv_slot_gather_scatter(
            src,
            dst,
            torch.tensor(ss),
            torch.tensor(ds),
            torch.tensor(st),
            torch.tensor(dt),
        )


def test_same_storage_aliasing_disjoint_allowed_overlap_rejected() -> None:
    buf = _rand_tensor((2, 4, 2, 4, 3, 8), torch.float32, seed=55)
    before = buf.clone()

    # Disjoint in-place (slot 0, t=0 -> slot 2, t=3; slot 1, t=2 -> slot 3, t=1): allowed!
    kv_slot_gather_scatter(
        buf,
        buf,
        torch.tensor([0, 1]),
        torch.tensor([2, 3]),
        torch.tensor([0, 2]),
        torch.tensor([3, 1]),
    )
    assert torch.equal(buf[:, 2, :, 3], before[:, 0, :, 0])
    assert torch.equal(buf[:, 3, :, 1], before[:, 1, :, 2])

    # Overlapping in-place (read (0, 1), write (0, 1)): rejected!
    with pytest.raises(ValueError, match="overlapping read/write"):
        kv_slot_gather_scatter(
            buf,
            buf,
            torch.tensor([0, 2]),
            torch.tensor([3, 0]),
            torch.tensor([1, 0]),
            torch.tensor([2, 1]),
        )

    # Disjoint views of same storage: reading sliced view overlapping write view (buf[:, 2]) rejected!
    v_src = buf[:, 0:3]
    v_dst = buf[:, 1:4]
    with pytest.raises(ValueError, match="overlapping read/write"):
        kv_slot_gather_scatter(
            v_src,
            v_dst,
            torch.tensor([2]),
            torch.tensor([1]),
        )


# ---------------------------------------------------------------------------
# 3. quant_i8_sym / dequant_i8_sym: zero rows, tolerances, NaN/Inf, group sizes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group_size", [None, 32, 64])
def test_quant_dequant_roundtrip_tolerances(dtype: torch.dtype, group_size: int | None) -> None:
    shape = (2, 3, 2, 2, 17, 128)  # prime S=17, D=128
    src = _rand_tensor(shape, dtype, seed=77)
    g = 128 if group_size is None else group_size
    dst_q = torch.empty(shape, dtype=torch.int8)
    scales = torch.empty((*shape[:-1], 128 // g), dtype=torch.float32)

    ss = torch.tensor([0, 2], dtype=torch.int64)
    ds = torch.tensor([1, 0], dtype=torch.int64)
    kv_slot_gather_scatter(
        src,
        dst_q,
        ss,
        ds,
        mode="quant_i8_sym",
        group_size=group_size,
        dst_scales=scales,
    )
    assert dst_q.dtype == torch.int8
    assert scales.dtype == torch.float32
    assert bool((dst_q[:, (0, 1)] >= -127).all()) and bool((dst_q[:, (0, 1)] <= 127).all())

    rec = torch.zeros_like(src)
    kv_slot_gather_scatter(
        dst_q,
        rec,
        ds,
        ss,
        mode="dequant_i8_sym",
        src_scales=scales,
    )

    for s_i, d_i in zip(ss.tolist(), ds.tolist()):
        x = src[:, s_i].double()
        x_hat = rec[:, s_i].double()
        s = scales[:, d_i].double().repeat_interleave(g, dim=-1)
        # Round-trip bound: <= 0.5 * scale + output dtype rounding ulp
        ulp_pad = {torch.float32: 1e-6, torch.float16: 4e-3, torch.bfloat16: 3e-2}[dtype]
        abs_err = (x - x_hat).abs()
        assert bool((abs_err <= 0.5 * s + ulp_pad).all()), (
            f"max abs_err={float(abs_err.max())}, max half_scale={float((0.5 * s).max())}"
        )
        # Cosine similarity >= 0.9995 per row
        cos = torch.nn.functional.cosine_similarity(x.reshape(-1, 128), x_hat.reshape(-1, 128), dim=-1)
        assert float(cos.min()) >= 0.9995


def test_quant_all_zero_and_constant_rows_and_prime_d() -> None:
    shape = (1, 3, 1, 1, 4, 13)  # prime D=13 (whole-row group_size=None)
    src = torch.zeros(shape, dtype=torch.float32)
    # Row 0: all zeros -> scale MUST be exactly 1.0, q all 0
    # Row 1: -0.0 only -> scale MUST be exactly 1.0, q all 0
    src[0, 0, 0, 0, 1, :] = -0.0
    # Row 2: constant 127.0 -> scale == 1.0, q all 127
    src[0, 0, 0, 0, 2, :] = 127.0
    # Row 3: constant -1.27 -> scale == 0.01, q all -127
    src[0, 0, 0, 0, 3, :] = -1.27

    dst_q = torch.full(shape, 7, dtype=torch.int8)
    scales = torch.full((*shape[:-1], 1), -5.0, dtype=torch.float32)
    kv_slot_gather_scatter(
        src,
        dst_q,
        torch.tensor([0]),
        torch.tensor([2]),
        mode="quant_i8_sym",
        dst_scales=scales,
    )
    assert float(scales[0, 2, 0, 0, 0, 0]) == 1.0
    assert torch.equal(dst_q[0, 2, 0, 0, 0], torch.zeros(13, dtype=torch.int8))
    assert float(scales[0, 2, 0, 0, 1, 0]) == 1.0
    assert torch.equal(dst_q[0, 2, 0, 0, 1], torch.zeros(13, dtype=torch.int8))
    assert float(scales[0, 2, 0, 0, 2, 0]) == pytest.approx(1.0, abs=1e-6)
    assert torch.equal(dst_q[0, 2, 0, 0, 2], torch.full((13,), 127, dtype=torch.int8))
    assert float(scales[0, 2, 0, 0, 3, 0]) == pytest.approx(0.01, abs=1e-6)
    assert torch.equal(dst_q[0, 2, 0, 0, 3], torch.full((13,), -127, dtype=torch.int8))
    assert bool(torch.isfinite(scales[0, 2]).all())


def test_quant_nan_inf_handling_and_strict_finite() -> None:
    shape = (1, 1, 1, 1, 3, 8)
    src = torch.ones(shape, dtype=torch.float32)
    # Row 0: finite
    # Row 1: contains +Inf and -Inf (no NaN)
    src[0, 0, 0, 0, 1, 2] = float("inf")
    src[0, 0, 0, 0, 1, 5] = float("-inf")
    # Row 2: contains NaN (plus Inf)
    src[0, 0, 0, 0, 2, 1] = float("nan")
    src[0, 0, 0, 0, 2, 4] = float("inf")

    dst_q = torch.empty(shape, dtype=torch.int8)
    scales = torch.empty((*shape[:-1], 1), dtype=torch.float32)

    with pytest.raises(ValueError, match="Non-finite"):
        kv_slot_gather_scatter(
            src,
            dst_q,
            torch.tensor([0]),
            torch.tensor([0]),
            mode="quant_i8_sym",
            dst_scales=scales,
            strict_finite=True,
        )

    kv_slot_gather_scatter(
        src,
        dst_q,
        torch.tensor([0]),
        torch.tensor([0]),
        mode="quant_i8_sym",
        dst_scales=scales,
        strict_finite=False,
    )
    assert math.isinf(float(scales[0, 0, 0, 0, 1, 0]))
    assert int(dst_q[0, 0, 0, 0, 1, 2]) == 127
    assert int(dst_q[0, 0, 0, 0, 1, 5]) == -127
    assert int(dst_q[0, 0, 0, 0, 1, 0]) == 0
    assert math.isnan(float(scales[0, 0, 0, 0, 2, 0]))
    assert torch.equal(dst_q[0, 0, 0, 0, 2], torch.zeros(8, dtype=torch.int8))


def test_quant_invalid_group_size_and_scale_alias_rejected() -> None:
    src = _rand_tensor((1, 2, 1, 1, 2, 12), torch.float32, seed=3)
    dst_q = torch.empty_like(src, dtype=torch.int8)
    scales = torch.empty((1, 2, 1, 1, 2, 2), dtype=torch.float32)

    with pytest.raises(ValueError, match="divide"):
        kv_slot_gather_scatter(
            src, dst_q, torch.tensor([0]), torch.tensor([1]),
            mode="quant_i8_sym", group_size=5, dst_scales=scales,
        )

    # Alias dst_scales to src buffer
    bad_scales = src[:, :, :, :, :, :2]
    with pytest.raises(ValueError, match="alias"):
        kv_slot_gather_scatter(
            src, dst_q, torch.tensor([0]), torch.tensor([1]),
            mode="quant_i8_sym", group_size=6, dst_scales=bad_scales,
        )


# ---------------------------------------------------------------------------
# 4. Ring-buffer append & randomized fuzz across tail-warp sizes
# ---------------------------------------------------------------------------


def test_kv_ring_slot_append_wraparound_and_sentinel() -> None:
    t_len = 8
    arena = torch.zeros((2, 6, 4, t_len, 5, 16), dtype=torch.float16)
    kv_new = _rand_tensor((2, 5, 4, 1, 5, 16), torch.float16, seed=99)
    dst_slots = torch.tensor([0, 3, -1, 5, 3], dtype=torch.int32)
    ring_pos = torch.tensor([0, 7, 2, 8, 16], dtype=torch.int32)  # mod 8 -> 0, 7, skip, 0, 0

    kv_ring_slot_append(arena, kv_new, dst_slots, ring_pos)
    assert torch.equal(arena[:, 0, :, 0], kv_new[:, 0, :, 0])
    assert torch.equal(arena[:, 3, :, 7], kv_new[:, 1, :, 0])
    assert torch.equal(arena[:, 5, :, 0], kv_new[:, 3, :, 0])
    assert torch.equal(arena[:, 3, :, 0], kv_new[:, 4, :, 0])
    # Slot 1, 2, 4 remain zero.
    assert torch.equal(arena[:, (1, 2, 4)], torch.zeros_like(arena[:, (1, 2, 4)]))

    # Duplicate wrapped ring target (slot 3, pos 1 and pos 9 -> both mod 8 == 1) rejected!
    with pytest.raises(ValueError, match="Duplicate active destination write"):
        kv_ring_slot_append(
            arena,
            kv_new[:, :2],
            torch.tensor([3, 3]),
            torch.tensor([1, 9]),
        )


@pytest.mark.parametrize("n_ops", [1, 31, 32, 33, 65])
def test_randomized_tail_warp_sizes_match_manual_oracle(n_ops: int) -> None:
    rng = torch.Generator(device="cpu").manual_seed(1000 + n_ops)
    n_src = 19
    n_dst = 70
    t_len = 3
    src = torch.randn((2, n_src, 2, t_len, 7, 16), generator=rng, dtype=torch.float32)
    dst = torch.full((2, n_dst, 2, t_len, 7, 16), -123.0, dtype=torch.float32)

    # Generate unique (dst_slot, dst_t) pairs plus ~15% sentinels.
    all_pairs = [(s, t) for s in range(n_dst) for t in range(t_len)]
    perm = torch.randperm(len(all_pairs), generator=rng)[:n_ops].tolist()
    chosen_dst = [all_pairs[p] for p in perm]

    ss_list, ds_list, st_list, dt_list = [], [], [], []
    for i, (d_s, d_t) in enumerate(chosen_dst):
        if i % 7 == 0:
            ss_list.append(-1)
        else:
            ss_list.append(int(torch.randint(0, n_src, (1,), generator=rng)))
        ds_list.append(d_s)
        st_list.append(int(torch.randint(0, t_len, (1,), generator=rng)))
        dt_list.append(d_t)

    kv_slot_gather_scatter(
        src,
        dst,
        torch.tensor(ss_list, dtype=torch.int32),
        torch.tensor(ds_list, dtype=torch.int32),
        torch.tensor(st_list, dtype=torch.int64),
        torch.tensor(dt_list, dtype=torch.int64),
        mode="identity",
    )

    for s_i, d_i, st_i, dt_i in zip(ss_list, ds_list, st_list, dt_list):
        if s_i == -1:
            assert torch.equal(
                dst[:, d_i, :, dt_i],
                torch.full_like(dst[:, d_i, :, dt_i], -123.0),
            )
            continue
        assert torch.equal(dst[:, d_i, :, dt_i], src[:, s_i, :, st_i])
