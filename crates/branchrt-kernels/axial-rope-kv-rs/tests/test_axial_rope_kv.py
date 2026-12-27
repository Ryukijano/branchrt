"""Kernel-Hub style tests for axial-rope-kv-rs.

- Reference tests always run (CPU, pure torch).
- CUDA .so parity tests run when build/libaxial_rope_kv.so exists and CUDA is
  available (i.e. on spark-1240 via ~/aimsenv/bin/python -m pytest, once pytest
  is installed; `verify_spark.py` remains the authoritative parity harness).
"""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference"))
sys.path.insert(0, str(ROOT))

from axial_rope_kv_ref import fused_ref  # noqa: E402

SO = ROOT / "build" / "libaxial_rope_kv.so"
needs_cuda = pytest.mark.skipif(
    not (SO.exists() and torch.cuda.is_available()),
    reason="libaxial_rope_kv.so not built or no CUDA device",
)

DT = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}


def _load_lib():
    lib = ctypes.CDLL(str(SO))
    lib.branchrt_axial_rope_version.restype = ctypes.c_char_p
    lib.branchrt_axial_rope_kv_launch_ptrs.restype = ctypes.c_int
    lib.branchrt_axial_rope_kv_launch_ptrs.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
    ]
    return lib


def _ptrs(tensors):
    arr = torch.tensor([int(t.data_ptr()) for t in tensors], dtype=torch.int64, device="cuda")
    return arr, int(arr.data_ptr())


def _launch(lib, qs, ks, qos, kos, caches, cq, sq, ck, sk, bq, bk, rp, shape, dtype):
    B, Hq, Hkv, Nq, Nk, D, T, S = shape
    keep = [_ptrs(qs), _ptrs(ks), _ptrs(qos), _ptrs(kos), _ptrs(caches)]
    rc = lib.branchrt_axial_rope_kv_launch_ptrs(
        keep[0][1], keep[1][1], keep[2][1], keep[3][1], keep[4][1],
        int(cq.data_ptr()), int(sq.data_ptr()), int(ck.data_ptr()), int(sk.data_ptr()),
        int(bq.data_ptr()) if bq is not None else None,
        int(bk.data_ptr()) if bk is not None else None,
        int(rp.data_ptr()) if rp is not None else None,
        len(qs), B, Hq, Hkv, Nq, Nk, D, T, S, DT[dtype],
        torch.cuda.current_stream().cuda_stream,
    )
    assert rc == 0, f"kernel launch rc={rc}"
    return keep


# ----------------------------- reference tests ------------------------------

def test_ref_shapes_and_ring_wrap():
    from test_axial_rope_ref import test_fused_ref_shapes_and_ring_wrap as t
    t()


def test_ref_bias_and_dtypes():
    from test_axial_rope_ref import test_fused_ref_bias_and_dtypes as t
    t()


# ------------------------------- .so parity ---------------------------------

@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias", [False, True])
def test_so_parity(dtype, bias):
    lib = _load_lib()
    torch.manual_seed(0)
    B, Hq, Hkv, Nq, Nk, D, T, S, L = 2, 2, 2, 6, 6, 8, 3, 3, 2
    qs = [torch.randn(B, Hq, Nq, D, device="cuda").to(dtype) for _ in range(L)]
    ks = [torch.randn(B, Hkv, Nk, D, device="cuda").to(dtype) for _ in range(L)]
    qos = [torch.empty_like(t) for t in qs]
    kos = [torch.empty_like(t) for t in ks]
    caches = [torch.zeros(B, Hkv, T, S, D, device="cuda", dtype=dtype) for _ in range(L)]
    cq = torch.randn(Nq, D, device="cuda").to(dtype)
    sq = torch.randn(Nq, D, device="cuda").to(dtype)
    ck = torch.randn(Nk, D, device="cuda").to(dtype)
    sk = torch.randn(Nk, D, device="cuda").to(dtype)
    bq = torch.randn(B, Nq, D, device="cuda").to(dtype) if bias else None
    bk = torch.randn(B, Nk, D, device="cuda").to(dtype) if bias else None
    rp = torch.tensor([T - 1, 0], dtype=torch.int32, device="cuda")

    _launch(lib, qs, ks, qos, kos, caches, cq, sq, ck, sk, bq, bk, rp,
            (B, Hq, Hkv, Nq, Nk, D, T, S), dtype)
    torch.cuda.synchronize()

    atol = 1e-4 if dtype == torch.float32 else 2e-2
    for i in range(L):
        rqo, rko, rco = fused_ref(qs[i], ks[i], cq, sq, ck, sk, bq, bk, caches[i], rp)
        for a, b in ((qos[i], rqo), (kos[i], rko), (caches[i], rco)):
            assert torch.allclose(a.float(), b.float(), atol=atol, rtol=atol), \
                f"layer {i} max={((a.float()-b.float()).abs().max().item()):.3e}"
