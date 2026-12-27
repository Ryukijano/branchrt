#!/usr/bin/env python3
"""GB10 parity / sanitizer / benchmark harness for fused axial RoPE + KV append."""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "reference"))
from axial_rope_kv_ref import fused_ref

DT = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}


def mem_available_gib() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1048576.0
    except OSError:
        pass
    return torch.cuda.mem_get_info()[0] / 1024**3


def load_lib(path: Path):
    lib = ctypes.CDLL(str(path))
    lib.branchrt_axial_rope_version.restype = ctypes.c_char_p
    lib.branchrt_axial_rope_version.argtypes = []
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


def ptr_array(tensors):
    if tensors is None:
        return None, None
    arr = torch.tensor([int(t.data_ptr()) for t in tensors], dtype=torch.int64, device="cuda")
    return arr, int(arr.data_ptr())


def launch(lib, qs, ks, qos, kos, caches, cq, sq, ck, sk, bq, bk, ring_pos, B, Hq, Hkv, Nq, Nk, D, T, S, dtype):
    aq, pq = ptr_array(qs)
    ak, pk = ptr_array(ks)
    ao, po = ptr_array(qos)
    ako, pko = ptr_array(kos)
    ac, pc = ptr_array(caches)
    stream = torch.cuda.current_stream().cuda_stream
    rc = lib.branchrt_axial_rope_kv_launch_ptrs(
        pq, pk, po, pko, pc,
        int(cq.data_ptr()), int(sq.data_ptr()), int(ck.data_ptr()), int(sk.data_ptr()),
        int(bq.data_ptr()) if bq is not None else None,
        int(bk.data_ptr()) if bk is not None else None,
        int(ring_pos.data_ptr()) if ring_pos is not None else None,
        len(qs), B, Hq, Hkv, Nq, Nk, D, T, S, DT[dtype], stream,
    )
    if rc != 0:
        raise RuntimeError(f"kernel launch rc={rc}")
    return (aq, ak, ao, ako, ac)


def make_case(B, Hq, Hkv, Nq, Nk, D, T, S, L=1, dtype=torch.float32, bias=False, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    qs = [torch.randn(B, Hq, Nq, D, device="cuda", generator=g).to(dtype) for _ in range(L)]
    ks = [torch.randn(B, Hkv, Nk, D, device="cuda", generator=g).to(dtype) for _ in range(L)]
    qos = [torch.empty_like(t) for t in qs]
    kos = [torch.empty_like(t) for t in ks]
    caches = [torch.zeros(B, Hkv, T, S, D, device="cuda", dtype=dtype) for _ in range(L)]
    cq = torch.randn(Nq, D, device="cuda", generator=g).to(dtype)
    sq = torch.randn(Nq, D, device="cuda", generator=g).to(dtype)
    ck = torch.randn(Nk, D, device="cuda", generator=g).to(dtype)
    sk = torch.randn(Nk, D, device="cuda", generator=g).to(dtype)
    bq = torch.randn(B, Nq, D, device="cuda", generator=g).to(dtype) if bias else None
    bk = torch.randn(B, Nk, D, device="cuda", generator=g).to(dtype) if bias else None
    rp = torch.tensor([T - 1 if i == 0 else 0 for i in range(B)], dtype=torch.int32, device="cuda")
    return qs, ks, qos, kos, caches, cq, sq, ck, sk, bq, bk, rp


def run_parity(lib, compact=False):
    checks = []
    def check(name, cond, detail=""):
        checks.append({"name": name, "pass": bool(cond), "detail": detail})
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")

    dtypes = [torch.float32, torch.float16] if compact else [torch.float32, torch.float16, torch.bfloat16]
    for dt in dtypes:
        for bias in ([False] if compact else [False, True]):
            L = 2 if compact else 3
            B, Hq, Hkv, Nq, Nk, D, T, S = 2, 2, 2, 6, 6, 8, 3, 3
            qs, ks, qos, kos, caches, cq, sq, ck, sk, bq, bk, rp = make_case(B,Hq,Hkv,Nq,Nk,D,T,S,L=L,dtype=dt,bias=bias)
            launch(lib, qs, ks, qos, kos, caches, cq, sq, ck, sk, bq, bk, rp, B,Hq,Hkv,Nq,Nk,D,T,S,dt)
            torch.cuda.synchronize()
            ok = True; md = 0.0
            for i in range(L):
                rqo, rko, rco = fused_ref(qs[i], ks[i], cq, sq, ck, sk, bq, bk, caches[i], rp)
                for a, b in ((qos[i], rqo), (kos[i], rko), (caches[i], rco)):
                    diff = (a.float() - b.float()).abs().max().item()
                    md = max(md, diff)
                    ok = ok and torch.allclose(a.float(), b.float(), atol=1e-4 if dt == torch.float32 else 2e-2, rtol=1e-3 if dt == torch.float32 else 2e-2)
            check(f"ptr_table_{str(dt).split('.')[1]}_bias{bias}", ok, f"max_abs={md:.3e}")

    # Sentinel ring_pos=-1 skips cache write while still writing k_out.
    B,Hq,Hkv,Nq,Nk,D,T,S = 2,2,2,6,6,8,3,3
    qs,ks,qos,kos,caches,cq,sq,ck,sk,bq,bk,rp = make_case(B,Hq,Hkv,Nq,Nk,D,T,S,dtype=torch.float32)
    rp[1] = -1
    launch(lib, qs, ks, qos, kos, caches, cq, sq, ck, sk, None, None, rp, B,Hq,Hkv,Nq,Nk,D,T,S,torch.float32)
    torch.cuda.synchronize()
    check("ring_pos_sentinel_skip", bool(torch.count_nonzero(caches[0][1]).item() == 0))
    return checks


def time_ms(fn, warmup=3, iters=15):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    st = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    en = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        st[i].record(); fn(); en[i].record()
    torch.cuda.synchronize()
    vals = [s.elapsed_time(e) for s, e in zip(st, en)]
    return statistics.median(vals), min(vals), max(vals)


def run_bench(lib):
    if mem_available_gib() < 30:
        return {"skipped": f"low memory {mem_available_gib():.1f} GiB"}
    L, B, Hq, Hkv, N, D, T, S = 7, 128, 4, 4, 602, 128, 8, 602
    qs, ks, qos, kos, caches, cq, sq, ck, sk, _, _, rp = make_case(B,Hq,Hkv,N,N,D,T,S,L=L,dtype=torch.float16)
    def run():
        return launch(lib, qs, ks, qos, kos, caches, cq, sq, ck, sk, None, None, rp, B,Hq,Hkv,N,N,D,T,S,torch.float16)
    keep = run()
    med, lo, hi = time_ms(run)
    # bytes: q read + q_out write + k read + k_out write + cache write (one frame per token) per layer
    per_layer = 2 * B*Hq*N*D*2 + 2 * B*Hkv*N*D*2 + B*Hkv*N*D*2
    rw_gb = per_layer * L / 1e9
    return {"L": L, "B": B, "Hq": Hq, "Hkv": Hkv, "N": N, "D": D, "dtype": "float16",
            "median_ms": med, "min_ms": lo, "max_ms": hi, "rw_gb": rw_gb, "eff_gbps": rw_gb / (med/1000.0),
            "mem_available_gib": round(mem_available_gib(), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=str(ROOT / "build" / "libaxial_rope_kv.so"))
    ap.add_argument("--sanitizer-only", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--out-json", default=str(ROOT / "axial_rope_gb10.json"))
    args = ap.parse_args()
    lib = load_lib(Path(args.so))
    print("Loaded:", lib.branchrt_axial_rope_version().decode())
    checks = run_parity(lib, compact=args.sanitizer_only)
    payload = {"version": lib.branchrt_axial_rope_version().decode(), "checks": checks,
               "passed": sum(c["pass"] for c in checks), "total": len(checks),
               "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    if args.bench and not args.sanitizer_only:
        payload["bench"] = run_bench(lib)
    Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Parity {payload['passed']}/{payload['total']} -> {args.out_json}")
    if payload["passed"] != payload["total"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
