"""pytest suite for DLPack 1.x PyCapsule inspection and fail-closed validation.

Tests that require the compiled capsule entry points skip cleanly until
`branchrt._native` exports `validate_dlpack_capsule` and `inspect_dlpack_capsule`.
"""

from __future__ import annotations

import pytest

import branchrt

capsule_api = pytest.mark.skipif(
    getattr(branchrt, "validate_dlpack_capsule", None) is None,
    reason="dlpack capsule API not built",
)


def _require_torch():
    return pytest.importorskip("torch")


def _dlpack_capsule(tensor):
    """Emits a DLPack 1.x versioned capsule across PyTorch 2.x releases."""
    try:
        return tensor.__dlpack__(max_version=(1, 3))
    except TypeError:
        return tensor.__dlpack__()


# --- pure-python sanity -----------------------------------------------------


def test_dlpack_constants_pure_python():
    assert branchrt.DL_CPU == 1
    assert branchrt.DL_CUDA == 2
    assert branchrt.DL_BOOL == 6
    assert branchrt.DLPACK_FLAG_BITMASK_READ_ONLY == 0x01
    assert branchrt.DLPACK_FLAG_BITMASK_IS_COPIED == 0x02


# --- native capsule bridge --------------------------------------------------


@capsule_api
def test_cuda_dlpack_available_returns_bool():
    avail = branchrt.cuda_dlpack_available()
    assert isinstance(avail, bool)


@capsule_api
def test_non_capsule_fails_closed():
    with pytest.raises((TypeError, branchrt.BranchError)):
        branchrt.inspect_dlpack_capsule("not-a-capsule")
    with pytest.raises((TypeError, branchrt.BranchError)):
        branchrt.validate_dlpack_capsule(123, branchrt.DL_CPU, 0, 64, 16)


@capsule_api
def test_legacy_unversioned_capsule_rejected():
    torch = _require_torch()
    t = torch.zeros((2, 4), dtype=torch.float32)
    # Without max_version, PyTorch emits legacy "dltensor" instead of "dltensor_versioned".
    legacy_cap = t.__dlpack__()
    with pytest.raises(branchrt.BranchError) as ei:
        branchrt.inspect_dlpack_capsule(legacy_cap)
    assert ei.value.code == "shape_or_stride_mismatch"

    with pytest.raises(branchrt.BranchError) as ei_val:
        branchrt.validate_dlpack_capsule(legacy_cap, branchrt.DL_CPU, 0, 32, 16)
    assert ei_val.value.code == "shape_or_stride_mismatch"


@capsule_api
def test_torch_cpu_inspect_and_validate_roundtrip():
    torch = _require_torch()
    t = torch.zeros((2, 4), dtype=torch.float32)
    cap = _dlpack_capsule(t)

    summary = branchrt.inspect_dlpack_capsule(cap)
    assert summary["version_major"] == 1
    assert summary["device_type"] == branchrt.DL_CPU
    assert summary["device_id"] == 0
    assert summary["dtype_code"] == branchrt.DL_FLOAT
    assert summary["dtype_bits"] == 32
    assert summary["dtype_lanes"] == 1
    assert summary["shape"] == [2, 4]
    assert summary["strides"] == [4, 1]
    assert summary["data_bytes"] == 32

    # Inspect is read-only and must not consume the capsule, so validate still succeeds.
    validated = branchrt.validate_dlpack_capsule(
        cap,
        branchrt.DL_CPU,
        0,
        t.numel() * t.element_size(),
        16,
    )
    assert validated["shape"] == [2, 4]
    assert validated["strides"] == [4, 1]


@capsule_api
def test_torch_non_contiguous_transpose_rejected():
    torch = _require_torch()
    t = torch.zeros((2, 4), dtype=torch.float32)
    transposed = t.t()
    assert not transposed.is_contiguous()

    with pytest.raises(branchrt.BranchError) as ei:
        branchrt.validate_dlpack_capsule(
            _dlpack_capsule(transposed),
            branchrt.DL_CPU,
            0,
            t.numel() * t.element_size(),
            16,
        )
    assert ei.value.code == "shape_or_stride_mismatch"


@capsule_api
def test_torch_bool_reports_canonical_8bit_dtype():
    torch = _require_torch()
    b = torch.zeros((4,), dtype=torch.bool)
    summary = branchrt.inspect_dlpack_capsule(_dlpack_capsule(b))
    assert summary["dtype_code"] == branchrt.DL_BOOL
    assert summary["dtype_bits"] == 8
    assert summary["dtype_lanes"] == 1
    assert summary["data_bytes"] == 4


@capsule_api
def test_torch_wrong_device_and_undersized_allocation_rejected():
    torch = _require_torch()
    t = torch.zeros((2, 4), dtype=torch.float32)

    with pytest.raises(branchrt.BranchError) as ei_dev:
        branchrt.validate_dlpack_capsule(
            _dlpack_capsule(t),
            branchrt.DL_CUDA,
            0,
            32,
            16,
        )
    assert ei_dev.value.code == "shape_or_stride_mismatch"

    with pytest.raises(branchrt.BranchError) as ei_size:
        branchrt.validate_dlpack_capsule(
            _dlpack_capsule(t),
            branchrt.DL_CPU,
            0,
            16,
            16,
        )
    assert ei_size.value.code == "shape_or_stride_mismatch"


@capsule_api
def test_torch_cuda_capsule_if_available():
    torch = _require_torch()
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available")

    ct = torch.zeros((2, 4), dtype=torch.float32, device="cuda")
    dev_id = ct.device.index or 0
    cap = _dlpack_capsule(ct)

    summary = branchrt.inspect_dlpack_capsule(cap)
    assert summary["version_major"] == 1
    assert summary["device_type"] == branchrt.DL_CUDA
    assert summary["device_id"] == dev_id
    assert summary["shape"] == [2, 4]
    assert summary["strides"] == [4, 1]

    validated = branchrt.validate_dlpack_capsule(
        cap,
        branchrt.DL_CUDA,
        dev_id,
        ct.numel() * ct.element_size(),
        16,
    )
    assert validated["device_type"] == branchrt.DL_CUDA
