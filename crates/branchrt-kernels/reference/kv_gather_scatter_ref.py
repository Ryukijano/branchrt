"""Reference implementation for BranchRT Kernel #1: kv_slot_gather_scatter.

Canonical 6D arena layout:
    src: [L, N_src_slots, H_kv, T_src, S, D]
    dst: [L, N_dst_slots, H_kv, T_dst, S, D]

Modes:
    - "identity": bit-preserving copy (fp32, fp16, bf16).
    - "quant_i8_sym": symmetric per-group quantization along D into int8 + fp32 scales.
    - "dequant_i8_sym": dequantization from int8 + fp32 scales into fp32/fp16/bf16.

All arithmetic for quantization/dequantization executes in float64 to serve as a
strict ground-truth oracle for future GPU implementations (cuda-oxide / .cu).
"""

from __future__ import annotations

from typing import Optional

import torch

SENTINEL = -1
SUPPORTED_FLOAT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
SUPPORTED_INDEX_DTYPES = (torch.int32, torch.int64)
SUPPORTED_MODES = ("identity", "quant_i8_sym", "dequant_i8_sym")


def _check_index_tensor(
    idx: torch.Tensor,
    name: str,
    expected_len: Optional[int] = None,
) -> torch.Tensor:
    if idx.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {tuple(idx.shape)}")
    if idx.dtype not in SUPPORTED_INDEX_DTYPES:
        raise ValueError(f"{name} must have dtype int32 or int64, got {idx.dtype}")
    if expected_len is not None and idx.shape[0] != expected_len:
        raise ValueError(
            f"{name} length {idx.shape[0]} does not match expected {expected_len}"
        )
    return idx.to(dtype=torch.int64)


def _tensor_storage_span(t: torch.Tensor) -> Optional[tuple[int, int, int]]:
    """Return (data_ptr_base, start_byte, end_byte_exclusive) for non-empty tensor."""
    if t.numel() == 0:
        return None
    elem_size = t.element_size()
    # Compute min and max element offset relative to storage_offset.
    # Supports arbitrary non-negative strides (negative strides unsupported in torch).
    max_rel = 0
    for dim, stride in zip(t.shape, t.stride()):
        if dim > 1:
            max_rel += (dim - 1) * stride
    storage = t.untyped_storage()
    start_byte = t.storage_offset() * elem_size
    end_byte = (t.storage_offset() + max_rel + 1) * elem_size
    return (storage.data_ptr(), start_byte, end_byte)


def _tensors_may_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device:
        return False
    sa = _tensor_storage_span(a)
    sb = _tensor_storage_span(b)
    if sa is None or sb is None:
        return False
    ptr_a, start_a, end_a = sa
    ptr_b, start_b, end_b = sb
    if ptr_a != ptr_b:
        return False
    return start_a < end_b and start_b < end_a


def validate_disjoint_destinations(
    src_slot: torch.Tensor,
    dst_slot: torch.Tensor,
    n_src_slots: int,
    n_dst_slots: int,
    src_t: Optional[torch.Tensor] = None,
    dst_t: Optional[torch.Tensor] = None,
    t_src: Optional[int] = None,
    t_dst: Optional[int] = None,
    *,
    same_storage: bool = False,
) -> list[int]:
    """Validate index bounds, sentinels, duplicate writes, and same-storage overlap.

    Returns the list of active operation indices `i` (where no index is -1).
    Raises ValueError on any contract violation.
    """
    ss = _check_index_tensor(src_slot, "src_slot").tolist()
    n_ops = len(ss)
    ds = _check_index_tensor(dst_slot, "dst_slot", expected_len=n_ops).tolist()

    if (src_t is None) != (dst_t is None):
        raise ValueError("src_t and dst_t must either both be provided or both be None")

    if src_t is not None and dst_t is not None:
        if t_src is None or t_dst is None:
            raise ValueError("t_src and t_dst bounds are required when src_t/dst_t are set")
        st = _check_index_tensor(src_t, "src_t", expected_len=n_ops).tolist()
        dt = _check_index_tensor(dst_t, "dst_t", expected_len=n_ops).tolist()
        has_t = True
    else:
        st = []
        dt = []
        has_t = False

    def _check_elem(val: int, bound: int, name: str, op_idx: int) -> None:
        if val < SENTINEL:
            raise ValueError(
                f"{name}[{op_idx}] = {val} is invalid (only -1 sentinel or 0..{bound - 1} allowed)"
            )
        if val >= bound:
            raise ValueError(
                f"{name}[{op_idx}] = {val} is out of bounds for extent {bound}"
            )

    active: list[int] = []
    seen_dst: dict[tuple[int, ...], int] = {}
    seen_src: set[tuple[int, ...]] = set()

    for i in range(n_ops):
        s_i = ss[i]
        d_i = ds[i]
        _check_elem(s_i, n_src_slots, "src_slot", i)
        _check_elem(d_i, n_dst_slots, "dst_slot", i)
        if has_t:
            st_i = st[i]
            dt_i = dt[i]
            assert t_src is not None and t_dst is not None
            _check_elem(st_i, t_src, "src_t", i)
            _check_elem(dt_i, t_dst, "dst_t", i)
            if s_i == SENTINEL or d_i == SENTINEL or st_i == SENTINEL or dt_i == SENTINEL:
                continue
            dst_key: tuple[int, ...] = (d_i, dt_i)
            src_key: tuple[int, ...] = (s_i, st_i)
        else:
            if s_i == SENTINEL or d_i == SENTINEL:
                continue
            dst_key = (d_i,)
            src_key = (s_i,)

        if dst_key in seen_dst:
            prev = seen_dst[dst_key]
            raise ValueError(
                f"Duplicate active destination write detected: ops {prev} and {i} "
                f"both write to destination key {dst_key}"
            )
        seen_dst[dst_key] = i
        seen_src.add(src_key)
        active.append(i)

    if same_storage:
        # Compare logical keys when offsets/slot-strides match; otherwise check
        # exact physical byte spans in kv_slot_gather_scatter.
        overlap = seen_src.intersection(seen_dst.keys())
        if overlap:
            sample = sorted(overlap)[0]
            raise ValueError(
                f"Aliased src/dst tensors have overlapping read/write key {sample}"
            )

    return active


def _validate_physical_alias_overlap(
    src: torch.Tensor,
    dst: torch.Tensor,
    active: list[int],
    ss_list: list[int],
    ds_list: list[int],
    has_t: bool,
    st_list: list[int],
    dt_list: list[int],
) -> None:
    """Reject any active (src op, dst op) pair whose physical storage byte ranges overlap."""
    elem = src.element_size()

    def _slice_span(t: torch.Tensor, slot: int, t_idx: Optional[int]) -> tuple[int, int]:
        base = t.storage_offset() + slot * t.stride(1)
        if t_idx is not None:
            base += t_idx * t.stride(3)
            dims = (t.shape[0], t.shape[2], t.shape[4], t.shape[5])
            strides = (t.stride(0), t.stride(2), t.stride(4), t.stride(5))
        else:
            dims = (t.shape[0], t.shape[2], t.shape[3], t.shape[4], t.shape[5])
            strides = (t.stride(0), t.stride(2), t.stride(3), t.stride(4), t.stride(5))
        max_rel = sum((d - 1) * st for d, st in zip(dims, strides) if d > 1)
        return base * elem, (base + max_rel + 1) * elem

    src_spans = [
        (i, _slice_span(src, ss_list[i], st_list[i] if has_t else None))
        for i in active
    ]
    dst_spans = [
        (i, _slice_span(dst, ds_list[i], dt_list[i] if has_t else None))
        for i in active
    ]
    for si, (s0, s1) in src_spans:
        for di, (d0, d1) in dst_spans:
            if s0 < d1 and d0 < s1:
                raise ValueError(
                    f"Aliased src/dst views have overlapping read/write byte range "
                    f"(src op {si} [{s0},{s1}) vs dst op {di} [{d0},{d1}))"
                )


def _quant_i8_sym_group_fp64(
    x: torch.Tensor,
    group_size: int,
    *,
    strict_finite: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor of shape [..., D] in float64 using symmetric per-group scaling.

    Returns (q_int8[..., D], scales_fp32[..., D // group_size]).
    """
    *prefix, d = x.shape
    if group_size <= 0 or d % group_size != 0:
        raise ValueError(f"group_size={group_size} must be > 0 and divide D={d}")
    n_groups = d // group_size

    x64 = x.to(dtype=torch.float64).reshape(*prefix, n_groups, group_size)
    if x64.numel() == 0:
        return (
            torch.empty(x.shape, dtype=torch.int8, device=x.device),
            torch.empty((*prefix, n_groups), dtype=torch.float32, device=x.device),
        )

    is_nan = torch.isnan(x64)
    is_inf = torch.isinf(x64)
    has_nan = is_nan.any(dim=-1)
    has_inf = is_inf.any(dim=-1)

    if strict_finite and bool((has_nan | has_inf).any().item()):
        raise ValueError("Non-finite value encountered in quant_i8_sym with strict_finite=True")

    # Mask non-finite values before taking finite group absmax.
    finite_abs = torch.where(is_nan | is_inf, torch.zeros_like(x64), x64.abs())
    absmax = finite_abs.amax(dim=-1)  # [..., n_groups]

    # Normal finite groups: scale = 1.0 when absmax == 0, else absmax / 127.0.
    scales = torch.where(absmax > 0.0, absmax / 127.0, torch.ones_like(absmax))
    # Avoid division by non-finite scales on flagged groups.
    scaled = torch.where(
        (has_nan | has_inf).unsqueeze(-1),
        torch.zeros_like(x64),
        x64 / scales.unsqueeze(-1),
    )
    # torch.round implements IEEE-754 round-to-nearest-even (rint).
    q64 = torch.clamp(torch.round(scaled), -127.0, 127.0)

    # Deterministic handling for Inf-only groups: +Inf -> +127, -Inf -> -127, finite -> 0.
    inf_only = has_inf & (~has_nan)
    if bool(inf_only.any().item()):
        inf_q = torch.where(
            torch.isposinf(x64),
            torch.full_like(x64, 127.0),
            torch.where(
                torch.isneginf(x64),
                torch.full_like(x64, -127.0),
                torch.zeros_like(x64),
            ),
        )
        q64 = torch.where(inf_only.unsqueeze(-1), inf_q, q64)
        scales = torch.where(inf_only, torch.full_like(scales, float("inf")), scales)

    # Deterministic handling for NaN groups: scale = NaN, q = 0 (avoids UB float->int8 cast).
    if bool(has_nan.any().item()):
        q64 = torch.where(has_nan.unsqueeze(-1), torch.zeros_like(x64), q64)
        scales = torch.where(has_nan, torch.full_like(scales, float("nan")), scales)

    q_out = q64.to(dtype=torch.int8).reshape(*prefix, d)
    scales_out = scales.to(dtype=torch.float32)
    return q_out, scales_out


def _dequant_i8_sym_group_fp64(
    q: torch.Tensor,
    scales: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize int8[..., D] with fp32 scales[..., D // G] into out_dtype via float64."""
    *prefix, d = q.shape
    if scales.shape[:-1] != tuple(prefix):
        raise ValueError(
            f"scales prefix shape {tuple(scales.shape[:-1])} does not match {tuple(prefix)}"
        )
    n_groups = scales.shape[-1]
    if n_groups <= 0 or d % n_groups != 0:
        raise ValueError(f"scales last dim {n_groups} must be > 0 and divide D={d}")
    group_size = d // n_groups

    q64 = q.to(dtype=torch.float64).reshape(*prefix, n_groups, group_size)
    s64 = scales.to(dtype=torch.float64).unsqueeze(-1)
    return (q64 * s64).reshape(*prefix, d).to(dtype=out_dtype)


def kv_slot_gather_scatter(
    src: torch.Tensor,
    dst: torch.Tensor,
    src_slot: torch.Tensor,
    dst_slot: torch.Tensor,
    src_t: Optional[torch.Tensor] = None,
    dst_t: Optional[torch.Tensor] = None,
    *,
    mode: str = "identity",
    group_size: Optional[int] = None,
    dst_scales: Optional[torch.Tensor] = None,
    src_scales: Optional[torch.Tensor] = None,
    validate_disjoint: bool = True,
    strict_finite: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Reference multi-layer KV/latent slot gather-scatter matching SPEC_KV_GATHER_SCATTER.md.

    Writes in-place into `dst` (and `dst_scales` when `mode == "quant_i8_sym"`).
    Returns `(dst, dst_scales)`.
    """
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {SUPPORTED_MODES}")
    if src.ndim != 6 or dst.ndim != 6:
        raise ValueError(
            f"src and dst must be 6D [L, N_slots, H_kv, T, S, D]; got "
            f"{tuple(src.shape)} and {tuple(dst.shape)}"
        )
    if src.device != dst.device:
        raise ValueError(f"src ({src.device}) and dst ({dst.device}) must be on the same device")

    l_s, n_src, h_s, t_src, s_s, d_s = src.shape
    l_d, n_dst, h_d, t_d, s_d, d_d = dst.shape
    if (l_s, h_s, s_s, d_s) != (l_d, h_d, s_d, d_d):
        raise ValueError(
            f"Mismatched (L, H_kv, S, D): src={(l_s, h_s, s_s, d_s)} vs dst={(l_d, h_d, s_d, d_d)}"
        )
    if src_t is None and dst_t is None and t_src != t_d:
        raise ValueError(
            f"When src_t/dst_t are None, T_src ({t_src}) must equal T_dst ({t_d})"
        )

    # Validate mode-specific dtypes and scale buffers.
    resolved_group: Optional[int] = None
    if mode == "identity":
        if src.dtype not in SUPPORTED_FLOAT_DTYPES:
            raise ValueError(f"identity mode requires float dtype, got {src.dtype}")
        if dst.dtype != src.dtype:
            raise ValueError(f"identity mode requires src.dtype == dst.dtype ({src.dtype} vs {dst.dtype})")
    elif mode == "quant_i8_sym":
        if src.dtype not in SUPPORTED_FLOAT_DTYPES:
            raise ValueError(f"quant_i8_sym requires float src dtype, got {src.dtype}")
        if dst.dtype != torch.int8:
            raise ValueError(f"quant_i8_sym requires int8 dst dtype, got {dst.dtype}")
        if dst_scales is None:
            raise ValueError("quant_i8_sym requires dst_scales tensor")
        if dst_scales.dtype != torch.float32:
            raise ValueError(f"dst_scales must be float32, got {dst_scales.dtype}")
        if dst_scales.device != dst.device:
            raise ValueError("dst_scales must be on the same device as dst")
        resolved_group = d_s if group_size is None else group_size
        if resolved_group <= 0 or d_s % resolved_group != 0:
            raise ValueError(
                f"group_size={resolved_group} must be > 0 and divide D={d_s}"
            )
        expected_scales = (l_d, n_dst, h_d, t_d, s_d, d_d // resolved_group)
        if tuple(dst_scales.shape) != expected_scales:
            raise ValueError(
                f"dst_scales shape {tuple(dst_scales.shape)} != expected {expected_scales}"
            )
        if _tensors_may_overlap(dst_scales, src) or _tensors_may_overlap(dst_scales, dst):
            raise ValueError("dst_scales must not alias src or dst")
    elif mode == "dequant_i8_sym":
        if src.dtype != torch.int8:
            raise ValueError(f"dequant_i8_sym requires int8 src dtype, got {src.dtype}")
        if dst.dtype not in SUPPORTED_FLOAT_DTYPES:
            raise ValueError(f"dequant_i8_sym requires float dst dtype, got {dst.dtype}")
        if src_scales is None:
            raise ValueError("dequant_i8_sym requires src_scales tensor")
        if src_scales.dtype != torch.float32:
            raise ValueError(f"src_scales must be float32, got {src_scales.dtype}")
        if src_scales.device != src.device:
            raise ValueError("src_scales must be on the same device as src")
        n_groups = src_scales.shape[-1] if src_scales.ndim == 6 else 0
        if n_groups <= 0 or d_s % n_groups != 0:
            raise ValueError(
                f"src_scales last dim {n_groups} must be > 0 and divide D={d_s}"
            )
        expected_scales = (l_s, n_src, h_s, t_src, s_s, n_groups)
        if tuple(src_scales.shape) != expected_scales:
            raise ValueError(
                f"src_scales shape {tuple(src_scales.shape)} != expected {expected_scales}"
            )
        if _tensors_may_overlap(src_scales, dst):
            raise ValueError("src_scales must not alias dst")

    same_storage = _tensors_may_overlap(src, dst)
    if same_storage and mode != "identity":
        raise ValueError(f"In-place src/dst aliasing is only supported for identity mode, got {mode!r}")

    # Always validate disjointness when validate_disjoint=True (default).
    exact_view_match = (
        src.storage_offset() == dst.storage_offset()
        and src.stride(1) == dst.stride(1)
        and (src_t is None or src.stride(3) == dst.stride(3))
    )
    if validate_disjoint:
        active = validate_disjoint_destinations(
            src_slot=src_slot,
            dst_slot=dst_slot,
            n_src_slots=n_src,
            n_dst_slots=n_dst,
            src_t=src_t,
            dst_t=dst_t,
            t_src=t_src,
            t_dst=t_d,
            same_storage=same_storage and exact_view_match,
        )
    else:
        ss = _check_index_tensor(src_slot, "src_slot").tolist()
        ds = _check_index_tensor(dst_slot, "dst_slot", expected_len=len(ss)).tolist()
        if (src_t is None) != (dst_t is None):
            raise ValueError("src_t and dst_t must either both be provided or both be None")
        if src_t is not None and dst_t is not None:
            st = _check_index_tensor(src_t, "src_t", expected_len=len(ss)).tolist()
            dt = _check_index_tensor(dst_t, "dst_t", expected_len=len(ss)).tolist()
            active = [
                i
                for i in range(len(ss))
                if ss[i] != SENTINEL and ds[i] != SENTINEL and st[i] != SENTINEL and dt[i] != SENTINEL
            ]
        else:
            active = [i for i in range(len(ss)) if ss[i] != SENTINEL and ds[i] != SENTINEL]

    if not active or l_s == 0 or h_s == 0 or s_s == 0 or d_s == 0:
        return dst, dst_scales

    ss_list = src_slot.to(dtype=torch.int64).tolist()
    ds_list = dst_slot.to(dtype=torch.int64).tolist()
    has_t = src_t is not None and dst_t is not None
    st_list = src_t.to(dtype=torch.int64).tolist() if has_t and src_t is not None else []
    dt_list = dst_t.to(dtype=torch.int64).tolist() if has_t and dst_t is not None else []

    if validate_disjoint and same_storage and not exact_view_match:
        _validate_physical_alias_overlap(
            src, dst, active, ss_list, ds_list, has_t, st_list, dt_list
        )

    # Stage all reads before writes when src and dst share storage (reference hygiene).
    staged_vals: list[tuple[int, torch.Tensor, Optional[torch.Tensor]]] = []
    for i in active:
        si = ss_list[i]
        di = ds_list[i]
        if has_t:
            src_slice = src[:, si, :, st_list[i], :, :]  # [L, H, S, D]
        else:
            src_slice = src[:, si, :, :, :, :]  # [L, H, T, S, D]

        if mode == "identity":
            out_val = src_slice.clone()
            out_sc = None
        elif mode == "quant_i8_sym":
            assert resolved_group is not None
            out_val, out_sc = _quant_i8_sym_group_fp64(
                src_slice,
                resolved_group,
                strict_finite=strict_finite,
            )
        else:
            assert src_scales is not None
            if has_t:
                sc_slice = src_scales[:, si, :, st_list[i], :, :]
            else:
                sc_slice = src_scales[:, si, :, :, :, :]
            out_val = _dequant_i8_sym_group_fp64(src_slice, sc_slice, dst.dtype)
            out_sc = None

        staged_vals.append((i, out_val, out_sc))

    for i, out_val, out_sc in staged_vals:
        di = ds_list[i]
        if has_t:
            ti = dt_list[i]
            dst[:, di, :, ti, :, :] = out_val
            if dst_scales is not None and out_sc is not None:
                dst_scales[:, di, :, ti, :, :] = out_sc
        else:
            dst[:, di, :, :, :, :] = out_val
            if dst_scales is not None and out_sc is not None:
                dst_scales[:, di, :, :, :, :] = out_sc

    return dst, dst_scales


def kv_ring_slot_append(
    arena: torch.Tensor,
    kv_new: torch.Tensor,
    dst_slots: torch.Tensor,
    ring_pos: torch.Tensor,
    *,
    mode: str = "identity",
    group_size: Optional[int] = None,
    dst_scales: Optional[torch.Tensor] = None,
    src_scales: Optional[torch.Tensor] = None,
    validate_disjoint: bool = True,
    strict_finite: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """In-place ring-buffer append: writes kv_new[:, i, :, 0] -> arena[:, dst_slots[i], :, ring_pos[i] % T]."""
    if kv_new.ndim != 6 or kv_new.shape[3] != 1:
        raise ValueError(
            f"kv_new must have shape [L, N_active, H_kv, 1, S, D], got {tuple(kv_new.shape)}"
        )
    if arena.ndim != 6:
        raise ValueError(f"arena must be 6D, got {tuple(arena.shape)}")

    n_active = kv_new.shape[1]
    t_len = arena.shape[3]
    if t_len <= 0:
        raise ValueError(f"arena T dimension must be > 0, got {t_len}")

    rp = _check_index_tensor(ring_pos, "ring_pos", expected_len=n_active)
    if bool((rp < SENTINEL).any().item()):
        raise ValueError("ring_pos must be >= -1 (-1 sentinel or non-negative cursor)")
    dst_t = torch.where(rp == SENTINEL, rp, torch.remainder(rp, t_len))
    src_slot = torch.arange(n_active, dtype=torch.int64, device=arena.device)
    src_t = torch.zeros(n_active, dtype=torch.int64, device=arena.device)

    return kv_slot_gather_scatter(
        src=kv_new,
        dst=arena,
        src_slot=src_slot,
        dst_slot=dst_slots,
        src_t=src_t,
        dst_t=dst_t,
        mode=mode,
        group_size=group_size,
        dst_scales=dst_scales,
        src_scales=src_scales,
        validate_disjoint=validate_disjoint,
        strict_finite=strict_finite,
    )
