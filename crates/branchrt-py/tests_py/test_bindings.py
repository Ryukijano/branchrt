"""pytest suite for `branchrt._native`.

Runs without CUDA. Tests that need the compiled extension skip cleanly when
`branchrt._native` is not built (`maturin develop --features python` is the
build path; the Rust-side `cargo test` covers the same contract).
"""

from __future__ import annotations

import pytest

import branchrt

native = pytest.mark.skipif(
    not branchrt._NATIVE_AVAILABLE, reason="branchrt._native not built"
)


def make_engine():
    return branchrt.Engine(
        budget_bytes=16 << 20, safety_margin_bytes=1 << 20, arch="gb10_sm121"
    )


def make_request(n=8, h=3, **kw):
    req = {
        "num_candidates": n,
        "horizon": h,
        "action_repeat": 1,
        "seed": 0xBADC0DE,
        "storage_dtype": "f32",
        "obs": [("obs", "f16", [256])],
    }
    req.update(kw)
    return req


# --- pure-python helpers (no extension needed) -----------------------------


def test_descriptor_builders_pure_python():
    assert branchrt.DLPACK_FLAG_BITMASK_READ_ONLY == 0x01
    assert branchrt.DLPACK_FLAG_BITMASK_IS_COPIED == 0x02
    d = branchrt.dlpack_desc(dtype="f16", shape=[4, 8])
    assert d["dtype_code"] == branchrt.DL_FLOAT
    assert d["dtype_bits"] == 16
    assert d["strides"] is None
    b = branchrt.dlpack_desc(dtype="bool", shape=[4])
    assert b["dtype_code"] == branchrt.DL_BOOL
    assert b["dtype_bits"] == 8
    e = branchrt.dlpack_expect(dtype="bf16", min_alignment=16)
    assert e["dtype_code"] == branchrt.DL_BFLOAT


# --- native extension -------------------------------------------------------


@native
def test_error_codes_exposed():
    codes = set(branchrt.error_codes())
    assert "handle_expired" in codes
    assert "shape_or_stride_mismatch" in codes
    assert "insufficient_memory_budget" in codes


@native
def test_dlpack_validation_fail_closed():
    expect = branchrt.dlpack_expect(dtype="f16")
    # Valid descriptor passes.
    branchrt.validate_dlpack_import(
        branchrt.dlpack_desc(dtype="f16", shape=[4, 8]), expect
    )
    # Wrong dtype raises BranchError with a stable code.
    with pytest.raises(branchrt.BranchError) as ei:
        branchrt.validate_dlpack_import(
            branchrt.dlpack_desc(dtype="f32", shape=[4, 8]), expect
        )
    assert ei.value.code == "shape_or_stride_mismatch"
    assert ei.value.retryable is False
    # Non-contiguous strides rejected (no silent .contiguous()).
    with pytest.raises(branchrt.BranchError) as ei:
        branchrt.validate_dlpack_import(
            branchrt.dlpack_desc(dtype="f16", shape=[4, 8], strides=[16, 2]),
            expect,
        )
    assert ei.value.code == "shape_or_stride_mismatch"


@native
def test_create_fork_execute_cancel():
    eng = make_engine()
    root = eng.create_state([("obs", "f16", [256])])
    kids = eng.fork_state(root, 4)
    assert len(kids) == 4

    res = eng.execute(make_request(n=8, h=3))
    assert res.status == "completed"
    assert res.completed_candidates == 8
    assert all(s is not None for s in res.scores)
    assert res.step_calls == 24
    assert res.host_copy_bytes == 0
    assert res.zero_leak is True

    # Chunk-size invariance (Invariant N2).
    res2 = eng.execute(make_request(n=8, h=3, chunk_size=3))
    assert res.scores == res2.scores

    # Pre-cancelled token → cooperative cancel, no leak.
    tok = eng.new_token()
    tok.cancel("graceful_chunk")
    res3 = eng.execute(make_request(n=8, h=3), token=tok)
    assert res3.status == "cancelled"
    assert res3.zero_leak is True


@native
def test_stale_handle_raises_structured_error():
    eng = make_engine()
    root = eng.create_state([("obs", "f16", [256])])
    kids = eng.fork_state(root, 2)
    eng.release_state(kids[0])
    with pytest.raises(branchrt.BranchError) as ei:
        eng.release_state(kids[0])
    assert ei.value.code == "handle_expired"
    assert ei.value.retryable is True
    assert ei.value.suggested_action


@native
def test_model_handle_and_token():
    eng = make_engine()
    mh = eng.model_handle()
    assert mh.model_id == "mock-v0"
    tok = eng.new_token()
    assert tok.exec_id == eng.next_exec_id()
    assert eng.cancel(999, "abort_stream") is False
