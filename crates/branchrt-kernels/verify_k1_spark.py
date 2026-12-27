"""GB10 parity, sanitizer, and steady-state benchmark harness for BranchRT Kernel #1.

Runnable directly under Spark's ~/aimsenv/bin/python (no pytest required).
Loads build/libkv_gather_scatter.so zero-copy via ctypes + torch CUDA data_ptr().
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "reference"))

from kv_gather_scatter_ref import (
    kv_ring_slot_append as ref_ring_append,
    kv_slot_gather_scatter as ref_k1,
)

MODE_IDENTITY = 0
MODE_QUANT_I8_SYM = 1
MODE_DEQUANT_I8_SYM = 2

DTYPE_MAP = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
}
IDX_DTYPE_MAP = {
    torch.int32: 0,
    torch.int64: 1,
}

ERR_NON_FINITE = 1 << 0
ERR_NEG_INDEX = 1 << 1
ERR_OOB_INDEX = 1 << 2
ERR_DUP_DST = 1 << 3
ERR_ALIAS_RW = 1 << 4

MIN_FREE_MEM_GIB = 25.0


def mem_available_gib() -> float:
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    return float("nan")


def check_mem_budget(label: str, est_extra_gib: float) -> bool:
    avail = mem_available_gib()
    if not math.isnan(avail) and (avail - est_extra_gib) < MIN_FREE_MEM_GIB:
        print(
            f"[SKIP] {label}: avail={avail:.1f} GiB, est_extra={est_extra_gib:.1f} GiB "
            f"would dip below {MIN_FREE_MEM_GIB:.0f} GiB floor"
        )
        return False
    return True


def load_k1_lib(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    lib.kv_k1_version.restype = ctypes.c_char_p
    lib.kv_k1_version.argtypes = []

    lib.kv_k1_validate_indices.restype = ctypes.c_int
    lib.kv_k1_validate_indices.argtypes = [
        ctypes.c_void_p,  # src_slot
        ctypes.c_void_p,  # dst_slot
        ctypes.c_void_p,  # src_t
        ctypes.c_void_p,  # dst_t
        ctypes.c_int,     # idx_dtype
        ctypes.c_int64,   # n_ops
        ctypes.c_int64,   # n_src_slots
        ctypes.c_int64,   # n_dst_slots
        ctypes.c_int64,   # t_src
        ctypes.c_int64,   # t_dst
        ctypes.c_int,     # has_t
        ctypes.c_int,     # check_alias
        ctypes.c_void_p,  # err_out
        ctypes.c_void_p,  # stream
    ]

    common_args = [
        ctypes.c_void_p,  # src
        ctypes.c_void_p,  # dst
        ctypes.c_void_p,  # src_scales
        ctypes.c_void_p,  # dst_scales
        ctypes.c_void_p,  # src_slot
        ctypes.c_void_p,  # dst_slot
        ctypes.c_void_p,  # src_t
        ctypes.c_void_p,  # dst_t
        ctypes.c_int,     # mode
        ctypes.c_int,     # data_dtype
        ctypes.c_int,     # idx_dtype
        ctypes.c_int,     # has_t
        ctypes.c_int64,   # L
        ctypes.c_int64,   # n_ops
        ctypes.c_int64,   # H_kv
        ctypes.c_int64,   # T_copy
        ctypes.c_int64,   # S
        ctypes.c_int64,   # D
        ctypes.c_int64,   # group_size
        ctypes.POINTER(ctypes.c_int64),  # src_strides[6]
        ctypes.POINTER(ctypes.c_int64),  # dst_strides[6]
        ctypes.POINTER(ctypes.c_int64),  # scale_strides[6]
        ctypes.c_int,     # strict_finite
        ctypes.c_void_p,  # err_out
        ctypes.c_void_p,  # stream
    ]
    lib.kv_slot_gather_scatter_6d.restype = ctypes.c_int
    lib.kv_slot_gather_scatter_6d.argtypes = common_args
    lib.kv_slot_gather_scatter_ptrs.restype = ctypes.c_int
    lib.kv_slot_gather_scatter_ptrs.argtypes = common_args
    return lib


def _strides6(t: Optional[torch.Tensor]) -> ctypes.Array:
    arr = (ctypes.c_int64 * 6)()
    if t is not None:
        assert t.ndim == 6
        for i in range(6):
            arr[i] = int(t.stride(i))
    return arr


def _strides6_from_5d(t: Optional[torch.Tensor]) -> ctypes.Array:
    arr = (ctypes.c_int64 * 6)()
    if t is not None:
        assert t.ndim == 5
        arr[0] = 0
        for i in range(5):
            arr[i + 1] = int(t.stride(i))
    return arr


def run_cuda_6d(
    lib: ctypes.CDLL,
    src: torch.Tensor,
    dst: torch.Tensor,
    src_slot: torch.Tensor,
    dst_slot: torch.Tensor,
    src_t: Optional[torch.Tensor] = None,
    dst_t: Optional[torch.Tensor] = None,
    *,
    mode: int = MODE_IDENTITY,
    group_size: Optional[int] = None,
    src_scales: Optional[torch.Tensor] = None,
    dst_scales: Optional[torch.Tensor] = None,
    strict_finite: bool = False,
    err_out: Optional[torch.Tensor] = None,
) -> int:
    data_dtype = DTYPE_MAP[src.dtype] if mode != MODE_DEQUANT_I8_SYM else DTYPE_MAP[dst.dtype]
    idx_dtype = IDX_DTYPE_MAP[src_slot.dtype]
    has_t = 1 if (src_t is not None and dst_t is not None) else 0
    l_dim, _, h_kv, t_src, s_dim, d_dim = src.shape
    t_copy = 1 if has_t else t_src
    g = int(d_dim if group_size is None else group_size)
    sc_tensor = dst_scales if mode == MODE_QUANT_I8_SYM else src_scales
    stream = torch.cuda.current_stream().cuda_stream
    return int(
        lib.kv_slot_gather_scatter_6d(
            src.data_ptr(),
            dst.data_ptr(),
            src_scales.data_ptr() if src_scales is not None else 0,
            dst_scales.data_ptr() if dst_scales is not None else 0,
            src_slot.data_ptr(),
            dst_slot.data_ptr(),
            src_t.data_ptr() if src_t is not None else 0,
            dst_t.data_ptr() if dst_t is not None else 0,
            mode,
            data_dtype,
            idx_dtype,
            has_t,
            l_dim,
            src_slot.shape[0],
            h_kv,
            t_copy,
            s_dim,
            d_dim,
            g,
            _strides6(src),
            _strides6(dst),
            _strides6(sc_tensor),
            1 if strict_finite else 0,
            err_out.data_ptr() if err_out is not None else 0,
            stream,
        )
    )


def make_ptr_table(tensors: list[torch.Tensor]) -> torch.Tensor:
    ptrs = torch.tensor([t.data_ptr() for t in tensors], dtype=torch.int64, device="cuda")
    return ptrs


def run_cuda_ptrs(
    lib: ctypes.CDLL,
    src_list: list[torch.Tensor],
    dst_list: list[torch.Tensor],
    src_ptrs: torch.Tensor,
    dst_ptrs: torch.Tensor,
    src_slot: torch.Tensor,
    dst_slot: torch.Tensor,
    src_t: Optional[torch.Tensor] = None,
    dst_t: Optional[torch.Tensor] = None,
    *,
    mode: int = MODE_IDENTITY,
    group_size: Optional[int] = None,
    src_scale_ptrs: Optional[torch.Tensor] = None,
    dst_scale_ptrs: Optional[torch.Tensor] = None,
    scale_proto: Optional[torch.Tensor] = None,
    strict_finite: bool = False,
    err_out: Optional[torch.Tensor] = None,
) -> int:
    s0, d0 = src_list[0], dst_list[0]
    data_dtype = DTYPE_MAP[s0.dtype] if mode != MODE_DEQUANT_I8_SYM else DTYPE_MAP[d0.dtype]
    idx_dtype = IDX_DTYPE_MAP[src_slot.dtype]
    has_t = 1 if (src_t is not None and dst_t is not None) else 0
    l_dim = len(src_list)
    _, h_kv, t_src, s_dim, d_dim = s0.shape
    t_copy = 1 if has_t else t_src
    g = int(d_dim if group_size is None else group_size)
    stream = torch.cuda.current_stream().cuda_stream
    return int(
        lib.kv_slot_gather_scatter_ptrs(
            src_ptrs.data_ptr(),
            dst_ptrs.data_ptr(),
            src_scale_ptrs.data_ptr() if src_scale_ptrs is not None else 0,
            dst_scale_ptrs.data_ptr() if dst_scale_ptrs is not None else 0,
            src_slot.data_ptr(),
            dst_slot.data_ptr(),
            src_t.data_ptr() if src_t is not None else 0,
            dst_t.data_ptr() if dst_t is not None else 0,
            mode,
            data_dtype,
            idx_dtype,
            has_t,
            l_dim,
            src_slot.shape[0],
            h_kv,
            t_copy,
            s_dim,
            d_dim,
            g,
            _strides6_from_5d(s0),
            _strides6_from_5d(d0),
            _strides6_from_5d(scale_proto),
            1 if strict_finite else 0,
            err_out.data_ptr() if err_out is not None else 0,
            stream,
        )
    )


def run_parity_suite(lib: ctypes.CDLL, sanitizer_compact: bool = False) -> dict:
    assert torch.cuda.is_available(), "CUDA required"
    results: dict = {"tests": {}, "max_errors": {}}
    passed = 0

    def record(name: str, ok: bool, detail: str = "") -> None:
        nonlocal passed
        results["tests"][name] = {"ok": ok, "detail": detail}
        if not ok:
            raise AssertionError(f"Parity test FAILED: {name}: {detail}")
        passed += 1
        print(f"  [PASS] {name}" + (f" ({detail})" if detail else ""))

    # 1. Identity bitwise exact across fp32/fp16/bf16 & int32/int64, sentinels, special floats
    dtypes = [torch.float16, torch.bfloat16, torch.float32]
    idx_dtypes = [torch.int32] if sanitizer_compact else [torch.int32, torch.int64]
    for dt in dtypes:
        for idt in idx_dtypes:
            shape_s = (2, 4, 3, 4, 7, 16)  # aligned vec16
            shape_d = (2, 6, 3, 4, 7, 16)
            src = torch.randn(shape_s, device="cuda", dtype=torch.float32).to(dt)
            src[0, 1, 0, 2, 0, 0] = -0.0
            src[0, 1, 0, 2, 0, 1] = 0.0
            src[0, 1, 0, 2, 0, 2] = float("inf")
            src[0, 1, 0, 2, 0, 3] = float("-inf")
            src[0, 1, 0, 2, 0, 4] = float("nan")
            dst_ref = torch.full(shape_d, 99.0, device="cuda", dtype=dt)
            dst_cu = dst_ref.clone()
            ss = torch.tensor([1, 3, -1, 0, 2], device="cuda", dtype=idt)
            ds = torch.tensor([4, 2, 1, -1, 0], device="cuda", dtype=idt)
            st = torch.tensor([2, 0, 1, 3, -1], device="cuda", dtype=idt)
            dt_i = torch.tensor([3, 1, 0, 2, 2], device="cuda", dtype=idt)
            ref_k1(src, dst_ref, ss, ds, st, dt_i, mode="identity")
            rc = run_cuda_6d(lib, src, dst_cu, ss, ds, st, dt_i, mode=MODE_IDENTITY)
            assert rc == 0, f"rc={rc}"
            vt = torch.int32 if dt == torch.float32 else torch.int16
            ok = bool(torch.equal(dst_cu.view(vt), dst_ref.view(vt)))
            record(f"identity_vec16_{str(dt).split('.')[1]}_{str(idt).split('.')[1]}", ok, "bitwise 0-diff")

    # 2. Scalar fallback: prime D=13, S=17, non-contiguous outer & last-dim strides
    for dt in dtypes:
        base_s = torch.randn((2, 4, 2, 3, 17, 26), device="cuda", dtype=torch.float32).to(dt)
        base_d = torch.full((2, 5, 2, 3, 17, 26), -42.0, device="cuda", dtype=dt)
        src = base_s[..., ::2]  # stride(-1) == 2, prime D=13
        dst_ref = base_d.clone()[..., ::2]
        dst_cu = base_d.clone()[..., ::2]
        ss = torch.tensor([0, 3, -1], device="cuda", dtype=torch.int64)
        ds = torch.tensor([4, 1, 2], device="cuda", dtype=torch.int64)
        st = torch.tensor([2, 0, 1], device="cuda", dtype=torch.int64)
        dt_i = torch.tensor([1, 2, 0], device="cuda", dtype=torch.int64)
        ref_k1(src, dst_ref, ss, ds, st, dt_i, mode="identity")
        rc = run_cuda_6d(lib, src, dst_cu, ss, ds, st, dt_i, mode=MODE_IDENTITY)
        assert rc == 0
        vt = torch.int32 if dt == torch.float32 else torch.int16
        record(f"identity_scalar_prime_noncontig_{str(dt).split('.')[1]}", bool(torch.equal(dst_cu.view(vt), dst_ref.view(vt))), "D=13 stride(-1)=2 bitwise")

    # 3. Non-contiguous outer strides (transposed [L, H, N, T, D, S] -> [L, N, H, T, S, D])
    src_nc = torch.randn((2, 3, 4, 2, 16, 5), device="cuda", dtype=torch.float16).permute(0, 2, 1, 3, 5, 4)
    dst_nc_ref = torch.zeros((2, 5, 3, 2, 16, 5), device="cuda", dtype=torch.float16).permute(0, 1, 2, 3, 5, 4)
    dst_nc_cu = dst_nc_ref.clone()
    ss = torch.tensor([0, 2, 3], device="cuda", dtype=torch.int32)
    ds = torch.tensor([4, 0, 2], device="cuda", dtype=torch.int32)
    ref_k1(src_nc, dst_nc_ref, ss, ds, mode="identity")
    rc = run_cuda_6d(lib, src_nc, dst_nc_cu, ss, ds, mode=MODE_IDENTITY)
    assert rc == 0
    record("identity_noncontig_outer_has_t0", bool(torch.equal(dst_nc_cu.view(torch.int16), dst_nc_ref.view(torch.int16))), "whole-slot has_t=0")

    # 4. Empty ops & zero extent
    empty_i = torch.empty((0,), device="cuda", dtype=torch.int32)
    s_e = torch.randn((2, 2, 1, 1, 4, 8), device="cuda", dtype=torch.float16)
    d_e = torch.zeros_like(s_e)
    rc = run_cuda_6d(lib, s_e, d_e, empty_i, empty_i, mode=MODE_IDENTITY)
    record("identity_empty_ops", rc == 0 and bool((d_e == 0).all()))

    # 5. Pointer-table multi-layer mode (L=8 separate tensors, single launch)
    L_ptrs = 8
    src_list = [torch.randn((4, 2, 3, 17, 64), device="cuda", dtype=torch.float16) for _ in range(L_ptrs)]
    dst_list_cu = [torch.full((6, 2, 3, 17, 64), 7.0, device="cuda", dtype=torch.float16) for _ in range(L_ptrs)]
    dst_list_ref = [t.clone() for t in dst_list_cu]
    sp = make_ptr_table(src_list)
    dp = make_ptr_table(dst_list_cu)
    ss = torch.tensor([0, 3, -1, 1], device="cuda", dtype=torch.int32)
    ds = torch.tensor([5, 2, 0, 1], device="cuda", dtype=torch.int32)
    st = torch.tensor([0, 2, 1, 1], device="cuda", dtype=torch.int32)
    dt_i = torch.tensor([2, 1, 0, 0], device="cuda", dtype=torch.int32)
    rc = run_cuda_ptrs(lib, src_list, dst_list_cu, sp, dp, ss, ds, st, dt_i, mode=MODE_IDENTITY)
    assert rc == 0
    ok_ptrs = True
    for l_i in range(L_ptrs):
        ref_k1(src_list[l_i].unsqueeze(0), dst_list_ref[l_i].unsqueeze(0), ss, ds, st, dt_i, mode="identity")
        if not torch.equal(dst_list_cu[l_i].view(torch.int16), dst_list_ref[l_i].view(torch.int16)):
            ok_ptrs = False
    record("identity_pointer_table_8L", ok_ptrs, "8 separate layer tensors, 1 launch")

    # 6. quant_i8_sym + dequant_i8_sym parity (warp path G=32,64,128 + small-group path G=13)
    groups = [None, 32, 13] if sanitizer_compact else [None, 32, 64, 13]
    for dt in dtypes:
        for g_in in groups:
            D = 128 if g_in != 13 else 26  # 26 = 2 * 13 (prime group!)
            g = D if g_in is None else g_in
            shape_s = (2, 3, 2, 2, 11, D)
            shape_d = (2, 4, 2, 2, 11, D)
            src = torch.randn(shape_s, device="cuda", dtype=torch.float32).to(dt)
            # Edge rows in slot 0: all-zero, -0.0, constant 127 (fp16-safe), +Inf/-Inf, NaN
            src[0, 0, 0, 0, 0, :] = 0.0
            src[0, 0, 0, 0, 1, :] = -0.0
            src[0, 0, 0, 0, 2, :] = 1.27
            src[0, 0, 0, 0, 3, 0] = float("inf")
            src[0, 0, 0, 0, 3, 1] = float("-inf")
            src[0, 0, 0, 0, 4, 2] = float("nan")

            dq_ref = torch.full(shape_d, 5, device="cuda", dtype=torch.int8)
            dq_cu = dq_ref.clone()
            sc_ref = torch.full((*shape_d[:-1], D // g), -9.0, device="cuda", dtype=torch.float32)
            sc_cu = sc_ref.clone()
            ss = torch.tensor([0, 2, -1], device="cuda", dtype=torch.int32)
            ds = torch.tensor([3, 1, 0], device="cuda", dtype=torch.int32)
            ref_k1(src, dq_ref, ss, ds, mode="quant_i8_sym", group_size=g, dst_scales=sc_ref)
            rc = run_cuda_6d(lib, src, dq_cu, ss, ds, mode=MODE_QUANT_I8_SYM, group_size=g, dst_scales=sc_cu)
            assert rc == 0

            # Compare scales (exact NaN/Inf match + finite abs/rel)
            fin_ref = torch.isfinite(sc_ref)
            nan_ok = bool(torch.equal(torch.isnan(sc_cu), torch.isnan(sc_ref)))
            inf_ok = bool(torch.equal(torch.isposinf(sc_cu), torch.isposinf(sc_ref)))
            sc_diff = float((sc_cu[fin_ref] - sc_ref[fin_ref]).abs().max().item()) if bool(fin_ref.any()) else 0.0
            # Compare quantized int8: allow <=1 LSB strictly at half-way ties (fp32 vs fp64 rintf)
            q_diff = (dq_cu.int() - dq_ref.int()).abs()
            max_q_diff = int(q_diff.max().item())
            n_q_1lsb = int((q_diff == 1).sum().item())
            # Zero rows must have scale == 1.0 and q == 0 exactly!
            zero_ok = (
                float(sc_cu[0, 3, 0, 0, 0, 0]) == 1.0
                and float(sc_cu[0, 3, 0, 0, 1, 0]) == 1.0
                and bool((dq_cu[0, 3, 0, 0, 0] == 0).all())
                and bool((dq_cu[0, 3, 0, 0, 1] == 0).all())
            )
            # Check sentinel untouched slot 0
            sent_ok = bool((dq_cu[:, 0] == 5).all()) and bool((sc_cu[:, 0] == -9.0).all())

            # Dequant parity (on finite rows slot 2 -> slot 1 -> back to slot 2)
            rec_ref = torch.zeros_like(src)
            rec_cu = torch.zeros_like(src)
            ref_k1(dq_cu, rec_ref, torch.tensor([1], device="cuda", dtype=torch.int32), torch.tensor([2], device="cuda", dtype=torch.int32), mode="dequant_i8_sym", src_scales=sc_cu)
            rc2 = run_cuda_6d(lib, dq_cu, rec_cu, torch.tensor([1], device="cuda", dtype=torch.int32), torch.tensor([2], device="cuda", dtype=torch.int32), mode=MODE_DEQUANT_I8_SYM, group_size=g, src_scales=sc_cu)
            assert rc2 == 0
            deq_diff = float((rec_cu[:, 2].float() - rec_ref[:, 2].float()).abs().max().item())
            cos = float(torch.nn.functional.cosine_similarity(
                src[:, 2].float().reshape(-1, D), rec_cu[:, 2].float().reshape(-1, D), dim=-1
            ).min().item())
            tol_deq = {torch.float32: 1e-6, torch.float16: 2e-3, torch.bfloat16: 2e-2}[dt]
            ok = nan_ok and inf_ok and zero_ok and sent_ok and sc_diff <= 1e-6 and max_q_diff <= 1 and deq_diff <= tol_deq and cos >= 0.9995
            tag = f"quant_dequant_{str(dt).split('.')[1]}_G{g}"
            results["max_errors"][tag] = {
                "scale_max_abs": sc_diff,
                "max_q_lsb": max_q_diff,
                "q_1lsb_count": n_q_1lsb,
                "deq_max_abs": deq_diff,
                "min_cos": cos,
            }
            record(tag, ok, f"sc={sc_diff:.2e}, q_max={max_q_diff} ({n_q_1lsb} @1LSB), deq={deq_diff:.2e}, cos={cos:.6f}")

    # 7. strict_finite error flag check
    err = torch.zeros((1,), device="cuda", dtype=torch.int32)
    s_nan = torch.ones((1, 1, 1, 1, 1, 32), device="cuda", dtype=torch.float16)
    s_nan[0, 0, 0, 0, 0, 3] = float("nan")
    dq_nan = torch.empty_like(s_nan, dtype=torch.int8)
    sc_nan = torch.empty((1, 1, 1, 1, 1, 1), device="cuda", dtype=torch.float32)
    z0 = torch.tensor([0], device="cuda", dtype=torch.int32)
    rc = run_cuda_6d(lib, s_nan, dq_nan, z0, z0, mode=MODE_QUANT_I8_SYM, group_size=32, dst_scales=sc_nan, strict_finite=True, err_out=err)
    record("quant_strict_finite_err_flag", rc == 0 and int(err.item()) == ERR_NON_FINITE, f"err={int(err.item())}")

    # 8. Device index validator (<-1, OOB, duplicate dst, duplicate -1 allowed, alias overlap)
    def run_val(ss_l, ds_l, st_l=None, dt_l=None, n_src=4, n_dst=4, t_s=3, t_d=3, check_alias=0):
        e = torch.zeros((1,), device="cuda", dtype=torch.int32)
        t_ss = torch.tensor(ss_l, device="cuda", dtype=torch.int32)
        t_ds = torch.tensor(ds_l, device="cuda", dtype=torch.int32)
        has_t = 1 if st_l is not None else 0
        t_st = torch.tensor(st_l, device="cuda", dtype=torch.int32) if has_t else None
        t_dt = torch.tensor(dt_l, device="cuda", dtype=torch.int32) if has_t else None
        rc_v = lib.kv_k1_validate_indices(
            t_ss.data_ptr(), t_ds.data_ptr(),
            t_st.data_ptr() if has_t else 0, t_dt.data_ptr() if has_t else 0,
            0, len(ss_l), n_src, n_dst, t_s, t_d, has_t, check_alias,
            e.data_ptr(), torch.cuda.current_stream().cuda_stream,
        )
        assert rc_v == 0
        return int(e.item())

    record("val_clean_with_dup_sentinels", run_val([0, 1, -1, 2], [3, 0, -1, -1]) == 0)
    record("val_reject_neg_lt_m1", bool(run_val([-2], [0]) & ERR_NEG_INDEX))
    record("val_reject_oob", bool(run_val([0], [4]) & ERR_OOB_INDEX))
    record("val_reject_dup_dst_t", bool(run_val([0, 1], [2, 2], [0, 1], [1, 1]) & ERR_DUP_DST))
    record("val_allow_same_slot_diff_t", run_val([0, 1], [2, 2], [0, 1], [0, 1]) == 0)
    record("val_reject_alias_overlap", bool(run_val([0, 2], [3, 0], [1, 0], [2, 1], check_alias=1) & ERR_ALIAS_RW))
    record("val_allow_alias_disjoint", run_val([0, 1], [2, 3], [0, 2], [3, 1], t_s=4, t_d=4, check_alias=1) == 0)

    # 9. Tail-warp sweep (1, 31, 32, 33, 65)
    if not sanitizer_compact:
        for n_ops in (1, 31, 32, 33, 65):
            src = torch.randn((2, 16, 2, 2, 5, 32), device="cuda", dtype=torch.float16)
            dst_ref = torch.full((2, 70, 2, 2, 5, 32), -5.0, device="cuda", dtype=torch.float16)
            dst_cu = dst_ref.clone()
            g = torch.Generator(device="cpu").manual_seed(2026 + n_ops)
            ss = torch.randint(-1, 16, (n_ops,), generator=g, dtype=torch.int32).cuda()
            ds = torch.randperm(70, generator=g, dtype=torch.int32)[:n_ops].cuda()
            ref_k1(src, dst_ref, ss, ds, mode="identity")
            rc = run_cuda_6d(lib, src, dst_cu, ss, ds, mode=MODE_IDENTITY)
            assert rc == 0
            record(f"tail_warp_nops_{n_ops}", bool(torch.equal(dst_cu.view(torch.int16), dst_ref.view(torch.int16))))

    # 10. Pointer-table quant + dequant (L=4)
    Lp = 4
    s_l = [torch.randn((3, 2, 1, 17, 128), device="cuda", dtype=torch.float16) for _ in range(Lp)]
    q_l = [torch.zeros((3, 2, 1, 17, 128), device="cuda", dtype=torch.int8) for _ in range(Lp)]
    sc_l = [torch.zeros((3, 2, 1, 17, 4), device="cuda", dtype=torch.float32) for _ in range(Lp)]
    r_l = [torch.zeros_like(t) for t in s_l]
    ss_p = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    ds_p = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
    rc = run_cuda_ptrs(
        lib, s_l, q_l, make_ptr_table(s_l), make_ptr_table(q_l), ss_p, ds_p,
        mode=MODE_QUANT_I8_SYM, group_size=32, dst_scale_ptrs=make_ptr_table(sc_l), scale_proto=sc_l[0]
    )
    assert rc == 0
    rc = run_cuda_ptrs(
        lib, q_l, r_l, make_ptr_table(q_l), make_ptr_table(r_l), ds_p, ss_p,
        mode=MODE_DEQUANT_I8_SYM, group_size=32, src_scale_ptrs=make_ptr_table(sc_l), scale_proto=sc_l[0]
    )
    assert rc == 0
    min_c = min(
        float(torch.nn.functional.cosine_similarity(
            s_l[i][(0, 2), :].float().reshape(-1, 128),
            r_l[i][(0, 2), :].float().reshape(-1, 128), dim=-1
        ).min().item())
        for i in range(Lp)
    )
    record("quant_dequant_ptr_table_4L", min_c >= 0.9995, f"min_cos={min_c:.6f}")

    torch.cuda.synchronize()
    results["passed"] = passed
    return results


def _time_torch_compile(fn, warmup: int = 5, iters: int = 20):
    try:
        compiled = torch.compile(fn, fullgraph=True)
        return _time_cuda_events(compiled, warmup=warmup, iters=iters), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _time_cuda_events(fn, warmup: int = 8, iters: int = 30) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times_ms.append(float(e0.elapsed_time(e1)))
    times_ms.sort()
    n = len(times_ms)
    return {
        "median_ms": statistics.median(times_ms),
        "p10_ms": times_ms[max(0, int(0.1 * n))],
        "p90_ms": times_ms[min(n - 1, int(0.9 * n))],
        "iters": iters,
    }


def run_benchmarks(lib: ctypes.CDLL) -> dict:
    benches: dict = {"gpu": torch.cuda.get_device_name(0), "cases": {}}
    torch.cuda.empty_cache()

    def add_case(name: str, rw_bytes: int, stats: dict, baseline_ms: Optional[float] = None, extra: Optional[dict] = None):
        gbps = (rw_bytes / 1e9) / (stats["median_ms"] / 1000.0)
        entry = {**stats, "rw_gb": round(rw_bytes / 1e9, 4), "eff_gbps": round(gbps, 2)}
        if baseline_ms is not None:
            entry["speedup_vs_base"] = round(baseline_ms / stats["median_ms"], 3)
        if extra:
            entry.update(extra)
        benches["cases"][name] = entry
        sp = f" ({entry['speedup_vs_base']:.2f}x)" if baseline_ms is not None else ""
        print(f"  [BENCH] {name}: med={stats['median_ms']:.3f} ms, eff={gbps:.1f} GB/s{sp}")

    # Case A: 40-layer separate tensors (real transformer KV shape), single-step ring append B=32 (1B-like)
    # 40 * 32 * 4 * 1 * 602 * 128 * 2 B = 0.789 GB per tensor side (1.578 GB R+W); arena T=8 is 6.31 GB!
    if check_mem_budget("1B_40L_ptrs_append_B32", 10.0):
        L, B, H, T, S, D = 40, 32, 4, 8, 602, 128
        arenas = [torch.zeros((B, H, T, S, D), device="cuda", dtype=torch.float16) for _ in range(L)]
        kv_new = [torch.randn((B, H, 1, S, D), device="cuda", dtype=torch.float16) for _ in range(L)]
        ss = torch.arange(B, device="cuda", dtype=torch.int32)
        ds = torch.arange(B, device="cuda", dtype=torch.int32)
        st = torch.zeros(B, device="cuda", dtype=torch.int32)
        dt = torch.full((B,), 5, device="cuda", dtype=torch.int32)
        sp_tbl = make_ptr_table(kv_new)
        dp_tbl = make_ptr_table(arenas)
        rw_bytes = 2 * L * B * H * 1 * S * D * 2

        # Baseline 1: naive Python per-layer torch.cat (roll) + copy
        def fn_cat_roll():
            outs = []
            for l in range(L):
                outs.append(torch.cat([arenas[l][:, :, 1:, :, :], kv_new[l]], dim=2))
            return outs
        cat_rw = L * B * H * (T + (T - 1) + 1) * S * D * 2  # reads 7 + 1, writes 8
        st_cat = _time_cuda_events(fn_cat_roll, warmup=3, iters=10)
        add_case("1B_40L_B32_torch_cat_roll", cat_rw, st_cat)

        # Also check 40L separate tensors quant_i8_sym encode & decode (single launch vs 40 Python launches)
        q_arenas = [torch.empty((B, H, 1, S, D), device="cuda", dtype=torch.int8) for _ in range(L)]
        sc_arenas = [torch.empty((B, H, 1, S, 1), device="cuda", dtype=torch.float32) for _ in range(L)]
        qp_tbl = make_ptr_table(q_arenas)
        scp_tbl = make_ptr_table(sc_arenas)
        q_ptrs_rw = L * B * H * S * (D * 2 + D + 4)

        def fn_py_q_ptrs():
            for l in range(L):
                x = kv_new[l].float()
                amax = x.abs().amax(dim=-1, keepdim=True)
                sc = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
                q_arenas[l].copy_(torch.clamp(torch.round(x / sc), -127, 127).to(torch.int8))
                sc_arenas[l].copy_(sc)
        st_pqp = _time_cuda_events(fn_py_q_ptrs, warmup=3, iters=10)
        add_case("1B_40L_B32_T1_py_loop_quant_i8", q_ptrs_rw, st_pqp)

        def quant_copy_impl(x, qout, scout):
            xf = x.float()
            amax = xf.abs().amax(dim=-1, keepdim=True)
            sc = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
            q = torch.clamp(torch.round(xf / sc), -127, 127).to(torch.int8)
            qout.copy_(q)
            scout.copy_(sc)
        try:
            quant_copy_compiled = torch.compile(quant_copy_impl, fullgraph=True)
            def fn_tc_q_ptrs():
                for l in range(L):
                    quant_copy_compiled(kv_new[l], q_arenas[l], sc_arenas[l])
            st_tcp = _time_cuda_events(fn_tc_q_ptrs, warmup=3, iters=10)
            add_case("1B_40L_B32_T1_torchcompile_loop_quant_i8", q_ptrs_rw, st_tcp)
        except Exception as exc:
            st_tcp = None
            benches["cases"]["1B_40L_B32_T1_torchcompile_loop_quant_i8"] = {"error": f"{type(exc).__name__}: {exc}"}

        def fn_k1_q_ptrs():
            rc = run_cuda_ptrs(
                lib, kv_new, q_arenas, sp_tbl, qp_tbl, ss, ds, st, st,
                mode=MODE_QUANT_I8_SYM, group_size=128, dst_scale_ptrs=scp_tbl, scale_proto=sc_arenas[0]
            )
            assert rc == 0
        st_kqp = _time_cuda_events(fn_k1_q_ptrs, warmup=3, iters=10)
        add_case("1B_40L_B32_T1_k1_ptrs_quant_i8", q_ptrs_rw, st_kqp, baseline_ms=st_pqp["median_ms"])
        if st_tcp is not None:
            benches["cases"]["1B_40L_B32_T1_k1_ptrs_quant_i8"]["speedup_vs_torchcompile_loop"] = round(st_tcp["median_ms"] / st_kqp["median_ms"], 3)
        del q_arenas, sc_arenas, qp_tbl, scp_tbl
        torch.cuda.empty_cache()

        # Baseline 2: PyTorch per-layer slice copy_ (no cat transient, 40 Python launches)
        def fn_py_slice():
            for l in range(L):
                arenas[l][:, :, 5:6, :, :].copy_(kv_new[l])
        st_slice = _time_cuda_events(fn_py_slice, warmup=5, iters=20)
        add_case("1B_40L_B32_py_loop_slice_copy", rw_bytes, st_slice)

        # Baseline 3: PyTorch per-layer index_copy_ (40 Python launches)
        idx_pos = torch.tensor([5], device="cuda", dtype=torch.int64)
        def fn_py_ic():
            for l in range(L):
                arenas[l].index_copy_(2, idx_pos, kv_new[l])
        st_ic = _time_cuda_events(fn_py_ic, warmup=5, iters=20)
        add_case("1B_40L_B32_py_loop_index_copy", rw_bytes, st_ic)

        # K1: single-launch 40-layer pointer-table kernel
        def fn_k1_ptrs():
            rc = run_cuda_ptrs(lib, kv_new, arenas, sp_tbl, dp_tbl, ss, ds, st, dt, mode=MODE_IDENTITY)
            assert rc == 0
        st_k1 = _time_cuda_events(fn_k1_ptrs, warmup=5, iters=20)
        add_case("1B_40L_B32_k1_ptrs_1launch", rw_bytes, st_k1, baseline_ms=st_ic["median_ms"], extra={"vs_cat_roll": round(st_cat["median_ms"] / st_k1["median_ms"], 2)})

        # Also test 1B_40L_B16_ctx2_prefix_share (ctx=2 shared immutable prefix slot 0 -> 16 branch slots)
        src_pfx = [torch.randn((1, H, 2, S, D), device="cuda", dtype=torch.float16) for _ in range(L)]
        ss_p = torch.zeros(16, device="cuda", dtype=torch.int32)
        ds_p = torch.arange(16, device="cuda", dtype=torch.int32)
        sp_pfx = make_ptr_table(src_pfx)
        pfx_rw = 16 * L * H * 2 * S * D * 2 + 16 * L * H * 2 * S * D * 2  # write 16*2 + read (L2 hit!)
        # Effective DRAM bytes: read 1 prefix + write 16 copies (vs PyTorch repeat writing 16 + reading 16? No, repeat reads 1 writes 16!)
        pfx_min_bytes = (1 + 16) * L * H * 2 * S * D * 2

        def fn_pfx_py():
            for l in range(L):
                arenas[l][:16, :, :2, :, :].copy_(src_pfx[l].expand(16, -1, -1, -1, -1))
        st_pfx_py = _time_cuda_events(fn_pfx_py, warmup=5, iters=20)
        add_case("1B_40L_B16_ctx2_py_expand_copy", pfx_min_bytes, st_pfx_py)

        def fn_pfx_k1():
            rc = run_cuda_ptrs(lib, src_pfx, arenas, sp_pfx, dp_tbl, ss_p, ds_p, mode=MODE_IDENTITY)
            assert rc == 0
        st_pfx_k1 = _time_cuda_events(fn_pfx_k1, warmup=5, iters=20)
        add_case("1B_40L_B16_ctx2_k1_ptrs_1launch", pfx_min_bytes, st_pfx_k1, baseline_ms=st_pfx_py["median_ms"])

        del arenas, kv_new, src_pfx, sp_tbl, dp_tbl, sp_pfx
        torch.cuda.empty_cache()

    # Case B: 6D Contiguous 1B B=16 single-launch identity & quant_i8_sym/dequant_i8_sym
    if check_mem_budget("1B_40L_6D_B16_quant", 14.0):
        L, B, H, T, S, D = 40, 16, 4, 8, 602, 128
        src6 = torch.randn((L, B, H, T, S, D), device="cuda", dtype=torch.float16)
        dst6 = torch.empty_like(src6)
        ss = torch.arange(B, device="cuda", dtype=torch.int32)
        ds = torch.arange(B - 1, -1, -1, device="cuda", dtype=torch.int32)
        rw6 = 2 * src6.numel() * 2

        st_pt_ic = _time_cuda_events(lambda: dst6.index_copy_(1, ds.long(), src6), warmup=3, iters=10)
        add_case("1B_40L_6D_B16_T8_torch_index_copy", rw6, st_pt_ic)

        def fn_k1_6d():
            rc = run_cuda_6d(lib, src6, dst6, ss, ds, mode=MODE_IDENTITY)
            assert rc == 0
        st_k1_6d = _time_cuda_events(fn_k1_6d, warmup=3, iters=10)
        add_case("1B_40L_6D_B16_T8_k1_identity", rw6, st_k1_6d, baseline_ms=st_pt_ic["median_ms"])

        # quant_i8_sym (G=128) & dequant_i8_sym on 40L, B=16, T=1 (realistic single-step KV compress/unpack!)
        del dst6
        torch.cuda.empty_cache()
        src_t1 = src6[:, :, :, :1, :, :].contiguous()  # 0.789 GB fp16
        del src6
        torch.cuda.empty_cache()
        dq_t1 = torch.empty_like(src_t1, dtype=torch.int8)  # 0.395 GB int8
        sc_t1 = torch.empty((*src_t1.shape[:-1], 1), device="cuda", dtype=torch.float32)  # 0.012 GB
        rec_t1 = torch.empty_like(src_t1)
        st_z = torch.zeros(B, device="cuda", dtype=torch.int32)
        q_rw = src_t1.numel() * 2 + dq_t1.numel() + sc_t1.numel() * 4

        def fn_py_quant():
            x = src_t1.float()
            amax = x.abs().amax(dim=-1, keepdim=True)
            sc = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
            q = torch.clamp(torch.round(x / sc), -127, 127).to(torch.int8)
            return q, sc
        st_pq = _time_cuda_events(fn_py_quant, warmup=5, iters=20)
        add_case("1B_40L_B16_T1_py_eager_quant_i8", q_rw, st_pq)
        st_cq, err_cq = _time_torch_compile(fn_py_quant, warmup=5, iters=20)
        if st_cq is not None:
            add_case("1B_40L_B16_T1_torchcompile_quant_i8", q_rw, st_cq)
        elif err_cq:
            benches["cases"]["1B_40L_B16_T1_torchcompile_quant_i8"] = {"error": err_cq}

        def fn_k1_quant():
            rc = run_cuda_6d(lib, src_t1, dq_t1, ss, ds, st_z, st_z, mode=MODE_QUANT_I8_SYM, group_size=128, dst_scales=sc_t1)
            assert rc == 0
        st_kq = _time_cuda_events(fn_k1_quant, warmup=5, iters=20)
        add_case("1B_40L_B16_T1_k1_quant_i8", q_rw, st_kq, baseline_ms=st_pq["median_ms"])
        if st_cq is not None:
            benches["cases"]["1B_40L_B16_T1_k1_quant_i8"]["speedup_vs_torch_compile"] = round(st_cq["median_ms"] / st_kq["median_ms"], 3)

        def fn_py_dequant():
            return (dq_t1.float() * sc_t1).to(torch.float16)
        st_pd = _time_cuda_events(fn_py_dequant, warmup=5, iters=20)
        add_case("1B_40L_B16_T1_py_eager_dequant_i8", q_rw, st_pd)
        st_cd, err_cd = _time_torch_compile(fn_py_dequant, warmup=5, iters=20)
        if st_cd is not None:
            add_case("1B_40L_B16_T1_torchcompile_dequant_i8", q_rw, st_cd)
        elif err_cd:
            benches["cases"]["1B_40L_B16_T1_torchcompile_dequant_i8"] = {"error": err_cd}

        def fn_k1_dequant():
            rc = run_cuda_6d(lib, dq_t1, rec_t1, ds, ss, st_z, st_z, mode=MODE_DEQUANT_I8_SYM, group_size=128, src_scales=sc_t1)
            assert rc == 0
        st_kd = _time_cuda_events(fn_k1_dequant, warmup=5, iters=20)
        add_case("1B_40L_B16_T1_k1_dequant_i8", q_rw, st_kd, baseline_ms=st_pd["median_ms"])
        if st_cd is not None:
            benches["cases"]["1B_40L_B16_T1_k1_dequant_i8"]["speedup_vs_torch_compile"] = round(st_cd["median_ms"] / st_kd["median_ms"], 3)

        # Also multi-layer pointer-table quant (40 separate tensors!) vs Python per-layer loop
        del src_t1, dq_t1, sc_t1, rec_t1
        torch.cuda.empty_cache()

    # Case C: 22M RoboJEPA-like (24L, B=32, H=4, T=1, S=602, D=128 fp16) quant & ptrs identity
    if check_mem_budget("22M_24L_B32_T1", 4.0):
        L, B, H, T, S, D = 24, 32, 4, 1, 602, 128
        s22 = torch.randn((L, B, H, T, S, D), device="cuda", dtype=torch.float16)
        q22 = torch.empty_like(s22, dtype=torch.int8)
        sc22 = torch.empty((L, B, H, T, S, 1), device="cuda", dtype=torch.float32)
        d22 = torch.empty_like(s22)
        ss = torch.arange(B, device="cuda", dtype=torch.int32)
        ds = torch.arange(B - 1, -1, -1, device="cuda", dtype=torch.int32)
        z = torch.zeros(B, device="cuda", dtype=torch.int32)
        q_rw = s22.numel() * 2 + q22.numel() + sc22.numel() * 4

        def fn_pq22():
            x = s22.float()
            amax = x.abs().amax(dim=-1, keepdim=True)
            sc = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
            q = torch.clamp(torch.round(x / sc), -127, 127).to(torch.int8)
            return q, sc
        st_pq22 = _time_cuda_events(fn_pq22, warmup=5, iters=20)
        add_case("22M_24L_B32_T1_py_eager_quant_i8", q_rw, st_pq22)
        st_cq22, err_cq22 = _time_torch_compile(fn_pq22, warmup=5, iters=20)
        if st_cq22 is not None:
            add_case("22M_24L_B32_T1_torchcompile_quant_i8", q_rw, st_cq22)
        elif err_cq22:
            benches["cases"]["22M_24L_B32_T1_torchcompile_quant_i8"] = {"error": err_cq22}

        def fn_kq22():
            rc = run_cuda_6d(lib, s22, q22, ss, ds, z, z, mode=MODE_QUANT_I8_SYM, group_size=128, dst_scales=sc22)
            assert rc == 0
        st_kq22 = _time_cuda_events(fn_kq22, warmup=5, iters=20)
        add_case("22M_24L_B32_T1_k1_quant_i8", q_rw, st_kq22, baseline_ms=st_pq22["median_ms"])
        if st_cq22 is not None:
            benches["cases"]["22M_24L_B32_T1_k1_quant_i8"]["speedup_vs_torch_compile"] = round(st_cq22["median_ms"] / st_kq22["median_ms"], 3)

        def fn_kd22():
            rc = run_cuda_6d(lib, q22, d22, ds, ss, z, z, mode=MODE_DEQUANT_I8_SYM, group_size=128, src_scales=sc22)
            assert rc == 0
        st_kd22 = _time_cuda_events(fn_kd22, warmup=5, iters=20)

        def fn_pd22():
            return (q22.float() * sc22).to(torch.float16)
        st_pd22 = _time_cuda_events(fn_pd22, warmup=5, iters=20)
        add_case("22M_24L_B32_T1_py_eager_dequant_i8", q_rw, st_pd22)
        st_cd22, err_cd22 = _time_torch_compile(fn_pd22, warmup=5, iters=20)
        if st_cd22 is not None:
            add_case("22M_24L_B32_T1_torchcompile_dequant_i8", q_rw, st_cd22)
        elif err_cd22:
            benches["cases"]["22M_24L_B32_T1_torchcompile_dequant_i8"] = {"error": err_cd22}
        add_case("22M_24L_B32_T1_k1_dequant_i8", q_rw, st_kd22, baseline_ms=st_pd22["median_ms"])
        if st_cd22 is not None:
            benches["cases"]["22M_24L_B32_T1_k1_dequant_i8"]["speedup_vs_torch_compile"] = round(st_cd22["median_ms"] / st_kd22["median_ms"], 3)
        del s22, q22, sc22, d22
        torch.cuda.empty_cache()

    benches["mem_available_gib_after"] = round(mem_available_gib(), 2)
    return benches


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=str(ROOT / "build" / "libkv_gather_scatter.so"))
    ap.add_argument("--sanitizer-only", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--out-json", default=str(ROOT / "bench_gb10_k1.json"))
    args = ap.parse_args()

    so_path = Path(args.so)
    assert so_path.exists(), f"Missing shared lib: {so_path}"
    lib = load_k1_lib(so_path)
    print(f"Loaded: {lib.kv_k1_version().decode()}")
    print(f"GPU: {torch.cuda.get_device_name(0)}, cc={torch.cuda.get_device_capability(0)}, MemAvailable={mem_available_gib():.1f} GiB")

    payload: dict = {
        "lib_version": lib.kv_k1_version().decode(),
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "compute_cap": list(torch.cuda.get_device_capability(0)),
        "mem_available_gib_start": round(mem_available_gib(), 2),
    }

    print("=== Running Parity Suite ===")
    payload["parity"] = run_parity_suite(lib, sanitizer_compact=args.sanitizer_only)
    print(f"Parity PASSED: {payload['parity']['passed']} checks")

    if args.bench and not args.sanitizer_only:
        print("=== Running GB10 Benchmarks ===")
        payload["bench"] = run_benchmarks(lib)

    if not args.sanitizer_only:
        out_path = Path(args.out_json)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote JSON: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
