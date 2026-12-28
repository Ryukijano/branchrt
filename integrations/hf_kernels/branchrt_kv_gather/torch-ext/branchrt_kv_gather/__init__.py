"""Hugging Face Kernels wrapper for BranchRT K1 (`kv_slot_gather_scatter`).

Follows `huggingface/kernels` dynamic namespace conventions: compiled ops are
loaded through the variant-scoped `_ops` handle created by `kernel-builder`,
never via a hardcoded global `torch.ops.branchrt` namespace.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

try:  # pragma: no cover - present when built by kernel-builder
    from ._ops import ops as _ops  # type: ignore[import-not-found]
except ImportError:
    _ops = None

# ABI constants mirroring `csrc/kv_gather_scatter.cu`.
MODE_IDENTITY = 0
MODE_QUANT_I8_SYM = 1
MODE_DEQUANT_I8_SYM = 2

DTYPE_FP32 = 0
DTYPE_FP16 = 1
DTYPE_BF16 = 2

IDX_I32 = 0
IDX_I64 = 1

ERR_NON_FINITE = 1 << 0
ERR_NEG_INDEX = 1 << 1
ERR_OOB_INDEX = 1 << 2
ERR_DUP_DST = 1 << 3
ERR_ALIAS_RW = 1 << 4

STATUS_OK = 0
STATUS_BAD_ARG = 1
STATUS_CUDA_ERR = 2
STATUS_VALIDATOR_LIMIT = 3

ERROR_BITS = {
    "ERR_NON_FINITE": ERR_NON_FINITE,
    "ERR_NEG_INDEX": ERR_NEG_INDEX,
    "ERR_OOB_INDEX": ERR_OOB_INDEX,
    "ERR_DUP_DST": ERR_DUP_DST,
    "ERR_ALIAS_RW": ERR_ALIAS_RW,
}

STATUS_CODES = {
    STATUS_OK: "ok",
    STATUS_BAD_ARG: "bad_arg",
    STATUS_CUDA_ERR: "cuda_error",
    STATUS_VALIDATOR_LIMIT: "validator_limit",
}

__all__ = [
    "DTYPE_BF16",
    "DTYPE_FP16",
    "DTYPE_FP32",
    "ERROR_BITS",
    "ERR_ALIAS_RW",
    "ERR_DUP_DST",
    "ERR_NEG_INDEX",
    "ERR_NON_FINITE",
    "ERR_OOB_INDEX",
    "IDX_I32",
    "IDX_I64",
    "MODE_DEQUANT_I8_SYM",
    "MODE_IDENTITY",
    "MODE_QUANT_I8_SYM",
    "STATUS_BAD_ARG",
    "STATUS_CODES",
    "STATUS_CUDA_ERR",
    "STATUS_OK",
    "STATUS_VALIDATOR_LIMIT",
    "gather_scatter_6d",
    "gather_scatter_ptrs",
    "is_compiled",
    "load_from_local",
    "validate_indices",
    "version",
]


def is_compiled() -> bool:
    """Return True when the native `kernel-builder` extension is loaded."""
    return _ops is not None


def _require_ops():
    if _ops is None:
        raise RuntimeError(
            "branchrt_kv_gather native extension is not built yet. "
            "Build with `kernel-builder build-and-copy` or load a compiled "
            "variant via `kernels.get_kernel('Ryukijano/branchrt-kv-gather', version=1)` "
            "or `kernels.get_local_kernel(path)`."
        )
    return _ops


def version() -> str:
    """Return the compiled CUDA kernel version string."""
    return str(_require_ops().kv_k1_version())


def validate_indices(
    src_slot,
    dst_slot,
    *,
    n_src_slots: int,
    n_dst_slots: int,
    err_out,
    src_t=None,
    dst_t=None,
    t_src: int = 0,
    t_dst: int = 0,
    check_alias: bool = True,
) -> int:
    """Run device-side slot/time bounds, duplicate-dst, and alias validation."""
    return int(
        _require_ops().kv_k1_validate_indices(
            src_slot,
            dst_slot,
            src_t,
            dst_t,
            int(n_src_slots),
            int(n_dst_slots),
            int(t_src),
            int(t_dst),
            bool(check_alias),
            err_out,
        )
    )


def gather_scatter_6d(
    src,
    dst,
    src_slot,
    dst_slot,
    *,
    mode: int = MODE_IDENTITY,
    group_size: int = 128,
    src_scales=None,
    dst_scales=None,
    src_t=None,
    dst_t=None,
    strict_finite: bool = False,
    err_out=None,
) -> int:
    """Launch K1 over canonical 6D tensors `[L, N_slots, H_kv, T, S, D]`."""
    return int(
        _require_ops().kv_slot_gather_scatter_6d(
            src,
            dst,
            src_scales,
            dst_scales,
            src_slot,
            dst_slot,
            src_t,
            dst_t,
            int(mode),
            int(group_size),
            bool(strict_finite),
            err_out,
        )
    )


def gather_scatter_ptrs(
    src_ptrs,
    dst_ptrs,
    src_slot,
    dst_slot,
    *,
    mode: int,
    data_dtype: int,
    num_layers: int,
    h_kv: int,
    t_copy: int,
    s_tokens: int,
    head_dim: int,
    src_strides: Sequence[int],
    dst_strides: Sequence[int],
    scale_strides: Optional[Sequence[int]] = None,
    src_scale_ptrs=None,
    dst_scale_ptrs=None,
    src_t=None,
    dst_t=None,
    group_size: int = 128,
    strict_finite: bool = False,
    err_out=None,
) -> int:
    """Launch K1 in a single kernel across `L` independent 5D layer buffers."""
    return int(
        _require_ops().kv_slot_gather_scatter_ptrs(
            src_ptrs,
            dst_ptrs,
            src_scale_ptrs,
            dst_scale_ptrs,
            src_slot,
            dst_slot,
            src_t,
            dst_t,
            int(mode),
            int(data_dtype),
            int(num_layers),
            int(h_kv),
            int(t_copy),
            int(s_tokens),
            int(head_dim),
            int(group_size),
            [int(x) for x in src_strides],
            [int(x) for x in dst_strides],
            [int(x) for x in (scale_strides or ())],
            bool(strict_finite),
            err_out,
        )
    )


def load_from_local(build_dir: str | Path):
    """Load a locally built variant directory using `huggingface/kernels`."""
    try:
        from kernels import get_local_kernel
    except ImportError as exc:
        raise RuntimeError(
            "The `kernels` package is not installed. Install it with `pip install kernels`."
        ) from exc
    return get_local_kernel(Path(build_dir))
