#!/usr/bin/env python3
"""Gate 1A DLPack 1.x stream-ordered handoff & reclamation verification on GB10.

Loads:
- libbrt_dlpack_bridge.so (compiled from real Rust `branchrt-cuda-sys`)
- libbrt_dlpack_test.so   (compiled from `dlpack_stream_test.cu` with ATen/dlpack.h static_asserts)
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import sys
import time
import torch

PyCapsule_New = ctypes.pythonapi.PyCapsule_New
PyCapsule_New.restype = ctypes.py_object
PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

PyCapsule_GetName = ctypes.pythonapi.PyCapsule_GetName
PyCapsule_GetName.restype = ctypes.c_char_p
PyCapsule_GetName.argtypes = [ctypes.py_object]

PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
PyCapsule_GetPointer.restype = ctypes.c_void_p
PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]

PyCapsule_SetName = ctypes.pythonapi.PyCapsule_SetName
PyCapsule_SetName.restype = ctypes.c_int
PyCapsule_SetName.argtypes = [ctypes.py_object, ctypes.c_char_p]

# Use raw void* for capsule destructor so ctypes does NOT Py_INCREF a dying PyCapsule (refcnt == 0).
_PyCapsule_GetName_Ptr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p)(
    ("PyCapsule_GetName", ctypes.pythonapi)
)
_PyCapsule_GetPointer_Ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)(
    ("PyCapsule_GetPointer", ctypes.pythonapi)
)
PyCapsuleDestructor = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


def make_capsule_destructor(bridge):
    @PyCapsuleDestructor
    def _destroy(cap_void_p):
        if not cap_void_p:
            return
        name = _PyCapsule_GetName_Ptr(cap_void_p)
        if name == b"dltensor_versioned":
            ptr = _PyCapsule_GetPointer_Ptr(cap_void_p, b"dltensor_versioned")
            if ptr:
                bridge.brt_bridge_call_deleter(ptr)
    return _destroy


class DLPackVersion(ctypes.Structure):
    _fields_ = [("major", ctypes.c_uint32), ("minor", ctypes.c_uint32)]


class DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class DLManagedTensorVersioned(ctypes.Structure):
    _fields_ = [
        ("version", DLPackVersion),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
        ("flags", ctypes.c_uint64),
        ("dl_tensor", DLTensor),
    ]


def load_libs(bridge_so: str, test_so: str):
    bridge = ctypes.CDLL(bridge_so)
    bridge.brt_bridge_ctx_new.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
    bridge.brt_bridge_ctx_new.restype = ctypes.c_void_p
    bridge.brt_bridge_ctx_free.argtypes = [ctypes.c_void_p]
    bridge.brt_bridge_slab_alloc.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_size_t, ctypes.c_int32]
    bridge.brt_bridge_slab_alloc.restype = ctypes.c_void_p
    bridge.brt_bridge_slab_free.argtypes = [ctypes.c_void_p]
    bridge.brt_bridge_slab_freeze.argtypes = [ctypes.c_void_p]
    bridge.brt_bridge_slab_ptr.argtypes = [ctypes.c_void_p]
    bridge.brt_bridge_slab_ptr.restype = ctypes.c_void_p
    bridge.brt_bridge_slab_device_type.argtypes = [ctypes.c_void_p]
    bridge.brt_bridge_slab_device_type.restype = ctypes.c_int32
    bridge.brt_bridge_slab_strong_count.argtypes = [ctypes.c_void_p]
    bridge.brt_bridge_slab_strong_count.restype = ctypes.c_size_t
    bridge.brt_bridge_slab_try_write.argtypes = [ctypes.c_void_p]
    bridge.brt_bridge_slab_try_write.restype = ctypes.c_int32
    bridge.brt_bridge_export_f32_versioned.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32
    ]
    bridge.brt_bridge_export_f32_versioned.restype = ctypes.c_void_p
    bridge.brt_bridge_call_deleter.argtypes = [ctypes.c_void_p]
    bridge.brt_bridge_stream_new.argtypes = [ctypes.c_int32]
    bridge.brt_bridge_stream_new.restype = ctypes.c_void_p
    bridge.brt_bridge_stream_raw.argtypes = [ctypes.c_void_p]
    bridge.brt_bridge_stream_raw.restype = ctypes.c_void_p
    bridge.brt_bridge_stream_sync.argtypes = [ctypes.c_void_p]
    bridge.brt_bridge_stream_sync.restype = ctypes.c_int32
    bridge.brt_bridge_stream_free.argtypes = [ctypes.c_void_p]
    bridge.brt_bridge_record_event_on_slab.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    bridge.brt_bridge_record_event_on_slab.restype = ctypes.c_void_p
    bridge.brt_bridge_event_query.argtypes = [ctypes.c_void_p]
    bridge.brt_bridge_event_query.restype = ctypes.c_int32
    bridge.brt_bridge_event_sync.argtypes = [ctypes.c_void_p]
    bridge.brt_bridge_event_sync.restype = ctypes.c_int32
    bridge.brt_bridge_event_free.argtypes = [ctypes.c_void_p]
    bridge.brt_bridge_poll_reclaim.argtypes = [ctypes.c_void_p]
    bridge.brt_bridge_poll_reclaim.restype = ctypes.c_int32
    bridge.brt_bridge_drain_reclaim.argtypes = [ctypes.c_void_p]
    bridge.brt_bridge_drain_reclaim.restype = ctypes.c_int32
    bridge.brt_bridge_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
    bridge.brt_bridge_get_stats.restype = ctypes.c_int32

    cu_test = ctypes.CDLL(test_so)
    cu_test.brt_test_abi_info.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)]
    cu_test.brt_test_abi_info.restype = ctypes.c_int32
    cu_test.brt_test_launch_delayed_write_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64, ctypes.c_float, ctypes.c_void_p
    ]
    cu_test.brt_test_launch_delayed_write_f32.restype = ctypes.c_int32
    cu_test.brt_test_verify_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_float, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)
    ]
    cu_test.brt_test_verify_f32.restype = ctypes.c_int32
    cu_test.brt_test_dlpack_consume_and_delete.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p
    ]
    cu_test.brt_test_dlpack_consume_and_delete.restype = ctypes.c_int32
    return bridge, cu_test


def get_stats(bridge, ctx) -> dict[str, int]:
    arr = (ctypes.c_uint64 * 8)()
    rc = bridge.brt_bridge_get_stats(ctx, arr)
    assert rc == 0
    return {
        "ledger_used_bytes": int(arr[0]),
        "ledger_peak_bytes": int(arr[1]),
        "ring_pending": int(arr[2]),
        "ring_reclaimed": int(arr[3]),
        "deleter_calls": int(arr[4]),
        "freed_immediately": int(arr[5]),
        "deferred_to_retirement": int(arr[6]),
        "sync_fallback_on_full_ring": int(arr[7]),
    }


def make_versioned_wrapper(bridge, ptr: int, dev_type: int, dev_id: int = 0, dtor=None):
    class RustDlpackView:
        def __init__(self):
            self._ptr = ptr

        def __dlpack_device__(self):
            return (dev_type, dev_id)

        def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
            assert self._ptr != 0, "capsule already consumed"
            raw_ptr = self._ptr
            self._ptr = 0
            return PyCapsule_New(raw_ptr, b"dltensor_versioned", dtor)

    return RustDlpackView()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge-so", required=True)
    ap.add_argument("--test-so", required=True)
    ap.add_argument("--sanitizer", action="store_true")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    bridge, cu_test = load_libs(args.bridge_so, args.test_so)
    cap_dtor = make_capsule_destructor(bridge)
    results: dict = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0),
        "sanitizer_mode": args.sanitizer,
        "checks": {},
    }

    # 1. C-ABI struct layout match against real ATen/dlpack.h
    sizes = (ctypes.c_int32 * 8)()
    offsets = (ctypes.c_int32 * 5)()
    assert cu_test.brt_test_abi_info(sizes, offsets) == 0
    abi_ok = (
        ctypes.sizeof(DLPackVersion) == sizes[0] == 8
        and ctypes.sizeof(DLDevice) == sizes[1] == 8
        and ctypes.sizeof(DLDataType) == sizes[2] == 4
        and ctypes.sizeof(DLTensor) == sizes[3] == 48
        and ctypes.sizeof(DLManagedTensorVersioned) == sizes[4] == 80
        and sizes[5] == 1  # READ_ONLY
        and sizes[6] == 2  # IS_COPIED
        and list(offsets) == [0, 8, 16, 24, 32]
    )
    assert abi_ok, f"ABI mismatch: sizes={list(sizes)}, offsets={list(offsets)}"
    results["checks"]["abi_layout_static_assert"] = {
        "passed": True,
        "sizes": list(sizes),
        "offsets": list(offsets),
        "dlpack_minor_in_torch": int(sizes[7]),
    }

    ctx = bridge.brt_bridge_ctx_new(64 * 1024 * 1024, 16)
    assert ctx
    try:
        n_rows, n_cols = (64, 64) if args.sanitizer else (1024, 1024)
        n_elems = n_rows * n_cols
        n_bytes = n_elems * 4
        # Keep spin short under sanitizer so memcheck/racecheck/synccheck stay fast.
        spin_cycles = 0 if args.sanitizer else 150_000_000

        # 2. Check PyTorch torch.from_dlpack behavior with dltensor_versioned (kDLCUDAManaged vs kDLCUDA)
        slab_pt = bridge.brt_bridge_slab_alloc(ctx, 0, n_bytes, 0)
        assert slab_pt
        native_dev_type = bridge.brt_bridge_slab_device_type(slab_pt)
        raw_managed = bridge.brt_bridge_export_f32_versioned(slab_pt, n_rows, n_cols, 0, 0)
        assert raw_managed
        managed_res = {"native_dev_type": native_dev_type, "torch_accepted_kdlcudamanaged": False}
        wrapper_m = make_versioned_wrapper(bridge, raw_managed, native_dev_type, dtor=cap_dtor)
        try:
            t_m = torch.from_dlpack(wrapper_m)
            managed_res["torch_accepted_kdlcudamanaged"] = True
            managed_res["tensor_device"] = str(t_m.device)
            managed_res["tensor_shape"] = list(t_m.shape)
            del t_m
            gc.collect()
        except Exception as e:
            managed_res["error"] = f"{type(e).__name__}: {e}"
            if wrapper_m._ptr != 0:
                bridge.brt_bridge_call_deleter(wrapper_m._ptr)
                wrapper_m._ptr = 0
        gc.collect()
        st_after_2 = get_stats(bridge, ctx)
        managed_res["pycapsule_dtor_reclaimed_on_error"] = (st_after_2["ledger_used_bytes"] == 0)
        managed_res["ledger_after_reject_bytes"] = st_after_2["ledger_used_bytes"]
        managed_res["deleter_calls_after_reject"] = st_after_2["deleter_calls"]
        # If PyTorch rejected device_type=13 AFTER renaming capsule without calling deleter,
        # record the leak honestly and do NOT double-free raw_managed.
        bridge.brt_bridge_slab_free(slab_pt)
        results["checks"]["pytorch_kdlcudamanaged_probe"] = managed_res
        print("AFTER 2:", st_after_2, flush=True)

        # 2b. Test PyTorch torch.from_dlpack consuming raw "dltensor_versioned" with kDLCUDA (2)
        slab_ro = bridge.brt_bridge_slab_alloc(ctx, 0, n_bytes, 1)
        assert slab_ro
        assert bridge.brt_bridge_slab_try_write(slab_ro) == 0, "unshared unfrozen slab must allow write"
        bridge.brt_bridge_slab_freeze(slab_ro)
        assert bridge.brt_bridge_slab_try_write(slab_ro) == 1, "frozen slab must deny write"

        raw_ro = bridge.brt_bridge_export_f32_versioned(slab_ro, n_rows, n_cols, 0, 1)
        assert raw_ro
        hdr = DLManagedTensorVersioned.from_address(raw_ro)
        assert hdr.version.major == 1 and hdr.version.minor == 3
        assert (hdr.flags & 1) == 1, f"expected READ_ONLY bit 0 set on frozen slab, got flags={hdr.flags}"
        assert hdr.dl_tensor.strides[0] == n_cols and hdr.dl_tensor.strides[1] == 1
        assert bridge.brt_bridge_slab_strong_count(slab_ro) == 2
        assert bridge.brt_bridge_slab_try_write(slab_ro) == 1

        stats_before_del = get_stats(bridge, ctx)
        t_ro = torch.from_dlpack(make_versioned_wrapper(bridge, raw_ro, 2))
        assert t_ro.shape == (n_rows, n_cols) and t_ro.dtype == torch.float32 and t_ro.is_cuda

        # Populate via PyTorch on a non-default torch.cuda.Stream and verify content!
        pt_stream = torch.cuda.Stream()
        with torch.cuda.stream(pt_stream):
            t_ro.fill_(3.25)
        pt_stream.synchronize()
        val0 = float(t_ro[0, 0].item())
        val_last = float(t_ro[-1, -1].item())
        assert val0 == 3.25 and val_last == 3.25

        # Also check whether PyTorch exposes read-only or allows write (record honestly!)
        read_only_enforced_by_torch = False
        try:
            t_ro[0, 0] = 9.0
            torch.cuda.synchronize()
        except Exception as e:
            read_only_enforced_by_torch = True
            read_only_err = f"{type(e).__name__}: {e}"
        else:
            read_only_err = None

        del t_ro
        gc.collect()
        stats_after_del = get_stats(bridge, ctx)
        assert stats_after_del["deleter_calls"] == stats_before_del["deleter_calls"] + 1
        assert bridge.brt_bridge_slab_strong_count(slab_ro) == 1
        bridge.brt_bridge_slab_free(slab_ro)
        results["checks"]["pytorch_dltensor_versioned_handoff"] = {
            "passed": True,
            "flags_had_read_only_bit0": True,
            "fill_verified": True,
            "pytorch_enforced_read_only_on_write": read_only_enforced_by_torch,
            "read_only_write_error": read_only_err,
            "deleter_calls_delta": stats_after_del["deleter_calls"] - stats_before_del["deleter_calls"],
        }
        print("AFTER 2b:", get_stats(bridge, ctx), flush=True)

        # 2c. Test passing raw PyCapsule directly (without __dlpack__ wrapper)
        slab_cap = bridge.brt_bridge_slab_alloc(ctx, 0, 4096, 0)
        raw_cap = bridge.brt_bridge_export_f32_versioned(slab_cap, 32, 32, 0, 1)
        cap = PyCapsule_New(raw_cap, b"dltensor_versioned", None)
        direct_cap_res = {"accepted": False}
        try:
            t_cap = torch.from_dlpack(cap)
            direct_cap_res["accepted"] = True
            direct_cap_res["shape"] = list(t_cap.shape)
            del t_cap
            gc.collect()
        except Exception as e:
            direct_cap_res["error"] = f"{type(e).__name__}: {e}"
            if PyCapsule_GetName(cap) == b"dltensor_versioned":
                bridge.brt_bridge_call_deleter(raw_cap)
        bridge.brt_bridge_slab_free(slab_cap)
        results["checks"]["pytorch_raw_capsule_probe"] = direct_cap_res
        print("AFTER 2c:", get_stats(bridge, ctx), "direct_cap_res:", direct_cap_res, "managed_res:", managed_res, flush=True)

        # 3. Real stream-ordered deferred reclamation test (non-default CUDA stream!)
        stats0 = get_stats(bridge, ctx)
        slab_s = bridge.brt_bridge_slab_alloc(ctx, 0, n_bytes, 0)
        assert slab_s
        data_ptr = bridge.brt_bridge_slab_ptr(slab_s)
        stream = bridge.brt_bridge_stream_new(0)
        assert stream
        raw_stream = bridge.brt_bridge_stream_raw(stream)

        # Export DLPack 1.3 tensor (producer keeps slab_s; consumer gets raw_dl)
        raw_dl = bridge.brt_bridge_export_f32_versioned(slab_s, n_rows, n_cols, 0, 1)
        assert raw_dl
        assert bridge.brt_bridge_slab_strong_count(slab_s) == 2
        assert bridge.brt_bridge_slab_try_write(slab_s) == 1, "shared slab must reject mutation"

        # Launch delayed sm_121a write kernel on non-default stream.
        base_val = 7.0
        rc = cu_test.brt_test_launch_delayed_write_f32(data_ptr, n_elems, spin_cycles, base_val, raw_stream)
        assert rc == 0, f"delayed write launch failed: {rc}"

        # Consumer registers completion event on the Rust SlabLease BEFORE releasing its capsule!
        poll_ev = bridge.brt_bridge_record_event_on_slab(slab_s, stream)
        assert poll_ev
        was_pending_before_drop = bridge.brt_bridge_event_query(poll_ev) == 1

        # Consumer deletes its DLPack handle AND producer releases its SlabLease while stream is in flight!
        bridge.brt_bridge_call_deleter(raw_dl)
        bridge.brt_bridge_slab_free(slab_s)

        stats_mid = get_stats(bridge, ctx)
        if not args.sanitizer:
            assert was_pending_before_drop, "expected delayed kernel to still be pending on host"
            assert stats_mid["deferred_to_retirement"] == stats0["deferred_to_retirement"] + 1, f"stats0={stats0} stats_mid={stats_mid}"
            assert stats_mid["ring_pending"] == 1, f"stats0={stats0} stats_mid={stats_mid}"
            assert stats_mid["ledger_used_bytes"] == stats0["ledger_used_bytes"] + n_bytes, (
                f"bytes must stay charged until event completes! n_bytes={n_bytes} stats0={stats0} stats_mid={stats_mid}"
            )

        # Wait by polling retirement ring until event finishes (never premature free!)
        poll_iters = 0
        t0 = time.monotonic()
        while get_stats(bridge, ctx)["ring_pending"] > 0:
            bridge.brt_bridge_poll_reclaim(ctx)
            poll_iters += 1
            if time.monotonic() - t0 > 10.0:
                raise TimeoutError("retirement ring did not reclaim within 10s")
            time.sleep(0.001)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert bridge.brt_bridge_event_sync(poll_ev) == 0
        stats_end = get_stats(bridge, ctx)
        assert stats_end["ledger_used_bytes"] == stats0["ledger_used_bytes"], f"leak in stream test: {stats0} -> {stats_end}"
        assert stats_end["ring_pending"] == 0
        assert stats_end["deleter_calls"] == stats0["deleter_calls"] + 1
        assert stats_end["ring_reclaimed"] >= stats0["ring_reclaimed"] + (0 if args.sanitizer else 1)

        bridge.brt_bridge_event_free(poll_ev)

        # 4. Separate allocation to verify kernel write/verify produces 0 corrupt elements
        #    through the exact DLPack consume+event+deleter path AND verifies PyTorch sees zero corruption.
        slab_v = bridge.brt_bridge_slab_alloc(ctx, 0, n_bytes, 0)
        ptr_v = bridge.brt_bridge_slab_ptr(slab_v)
        raw_v = bridge.brt_bridge_export_f32_versioned(slab_v, n_rows, n_cols, 0, 1)
        rc = cu_test.brt_test_launch_delayed_write_f32(ptr_v, n_elems, 0, 13.0, raw_stream)
        assert rc == 0
        bad_count = ctypes.c_int32(-1)
        rc = cu_test.brt_test_verify_f32(ptr_v, n_elems, 13.0, raw_stream, ctypes.byref(bad_count))
        assert rc == 0 and bad_count.value == 0, f"corruption detected: rc={rc}, bad={bad_count.value}"

        # Borrow via PyTorch and verify every single element matches expected pattern!
        t_v = torch.from_dlpack(make_versioned_wrapper(bridge, raw_v, 2, dtor=cap_dtor))
        torch.cuda.synchronize()
        idx_mod = (torch.arange(n_elems, device="cuda", dtype=torch.int64) % 1024).to(torch.float32)
        expected = (13.0 + idx_mod * 0.5).view(n_rows, n_cols)
        max_abs_err = float((t_v - expected).abs().max().item())
        assert max_abs_err == 0.0, f"PyTorch saw mismatch: {max_abs_err}"
        del t_v, expected, idx_mod
        gc.collect()
        bridge.brt_bridge_slab_free(slab_v)
        bridge.brt_bridge_stream_free(stream)

        # Drain any residual ring entries before checking zero-leak.
        bridge.brt_bridge_drain_reclaim(ctx)
        final_stats = get_stats(bridge, ctx)
        assert final_stats["ledger_used_bytes"] == stats0["ledger_used_bytes"], f"leak detected: {stats0} -> {final_stats}"
        assert final_stats["ring_pending"] == 0

        results["checks"]["stream_ordered_deferred_reclamation"] = {
            "passed": True,
            "was_pending_before_drop": was_pending_before_drop,
            "deferred_to_retirement_delta": stats_mid["deferred_to_retirement"] - stats0["deferred_to_retirement"],
            "ledger_bytes_retained_while_pending": stats_mid["ledger_used_bytes"],
            "poll_iters": poll_iters,
            "wait_ms": round(elapsed_ms, 3),
            "bad_elements_gpu_verify": bad_count.value,
            "pytorch_max_abs_err": max_abs_err,
            "final_stats": final_stats,
        }

        # 5. Empirical check of the unregistered consumer stream caveat:
        #    DLPack deleter(self) receives NO stream argument. When a consumer
        #    launches work on a non-default torch.cuda.Stream without registering
        #    its completion event back to the producer, dropping the tensor invokes
        #    deleter immediately (so producer frees immediately unless it holds its
        #    own lease or synchronizes the consumer stream before freeing!).
        st_u0 = get_stats(bridge, ctx)
        slab_u = bridge.brt_bridge_slab_alloc(ctx, 0, n_bytes, 0)
        raw_u = bridge.brt_bridge_export_f32_versioned(slab_u, n_rows, n_cols, 0, 1)
        t_u = torch.from_dlpack(make_versioned_wrapper(bridge, raw_u, 2))
        s_u = torch.cuda.Stream()
        with torch.cuda.stream(s_u):
            t_u.fill_(1.0)
        # Keep producer lease alive until s_u finishes so we observe deleter firing safely!
        del t_u
        gc.collect()
        st_u_mid = get_stats(bridge, ctx)
        s_u.synchronize()
        bridge.brt_bridge_slab_free(slab_u)
        st_u_end = get_stats(bridge, ctx)
        results["checks"]["unregistered_consumer_stream_caveat"] = {
            "deleter_fired_on_drop_without_event": (st_u_mid["deleter_calls"] - st_u0["deleter_calls"]) == 1,
            "deferred_without_registered_event": (st_u_end["deferred_to_retirement"] - st_u0["deferred_to_retirement"]) == 0,
            "freed_immediately_when_producer_released_after_sync": (st_u_end["freed_immediately"] - st_u0["freed_immediately"]) == 1,
            "note": "DLPack deleter has no stream parameter; producer MUST synchronize or require consumer event registration before freeing.",
        }
    finally:
        bridge.brt_bridge_ctx_free(ctx)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
