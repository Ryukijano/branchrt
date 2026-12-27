#!/usr/bin/env python3
"""GB10 parity / sanitizer / benchmark harness for K2 Mode A fallback."""
from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "reference"))
from traj_risk_ref import latent_goal_score_ref

DT = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}
MET = {"l1": 0, "l2": 1, "cosine": 2}


def load_lib(path):
    lib = ctypes.CDLL(str(path))
    lib.branchrt_traj_risk_version.restype = ctypes.c_char_p
    lib.branchrt_traj_risk_version.argtypes = []
    lib.branchrt_traj_risk_launch.restype = ctypes.c_int
    lib.branchrt_traj_risk_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
    ]
    return lib


def launch(lib, z, goal, weights, valid_len, metric, gamma=1.0, eps=1e-8):
    B, T, V, P, D = z.shape
    partial = torch.empty((B, T, V), dtype=torch.float32, device="cuda")
    score = torch.empty((B,), dtype=torch.float32, device="cuda")
    step = torch.empty((B, T, V), dtype=torch.float32, device="cuda")
    goal_batch = 1 if goal.ndim == 4 else 0
    rc = lib.branchrt_traj_risk_launch(
        int(z.data_ptr()), int(goal.data_ptr()), int(weights.data_ptr()),
        int(valid_len.data_ptr()) if valid_len is not None else None,
        int(partial.data_ptr()), int(score.data_ptr()), int(step.data_ptr()),
        B, T, V, P, D, DT[z.dtype], MET[metric], goal_batch, gamma, eps,
        torch.cuda.current_stream().cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"launch rc={rc}")
    return score, step, partial


def run_parity(lib, compact=False):
    checks = []
    def check(name, cond, detail=""):
        checks.append({"name": name, "pass": bool(cond), "detail": detail})
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")

    dtypes = [torch.float32, torch.float16] if compact else [torch.float32, torch.float16, torch.bfloat16]
    metrics = ["l1", "cosine"] if compact else ["l1", "l2", "cosine"]
    for dt in dtypes:
        for metric in metrics:
            g = torch.Generator(device="cuda").manual_seed(11)
            B, T, V, P, D = (2, 3, 2, 5, 7) if compact else (2, 3, 2, 6, 8)
            z = torch.randn(B, T, V, P, D, device="cuda", generator=g).to(dt)
            goal = torch.randn(V, P, D, device="cuda", generator=g).to(dt)
            w = torch.tensor([1.0, 0.5], device="cuda")
            vl = torch.tensor([2, 1], dtype=torch.int32, device="cuda")
            # mask invalid NaN for this finite test
            z[1, 1:] = 0
            score, step, partial = launch(lib, z, goal, w, vl, metric, gamma=0.9)
            torch.cuda.synchronize()
            rs, rst = latent_goal_score_ref(z, goal, w, metric=metric, gamma=0.9, valid_len=vl)
            smax = (score - rs).abs().max().item()
            dmax = (step - rst).abs().max().item()
            tol = 1e-4 if dt == torch.float32 else 3e-2
            ok = torch.allclose(score, rs, atol=tol, rtol=tol) and torch.allclose(step, rst, atol=tol, rtol=tol)
            check(f"{metric}_{str(dt).split('.')[1]}", ok, f"score_max={smax:.3e} step_max={dmax:.3e}")
    # goal batch + NaN propagation + masked NaN ignored
    B, T, V, P, D = 1, 2, 1, 4, 4
    z = torch.randn(B, T, V, P, D, device="cuda")
    goal = torch.randn(B, V, P, D, device="cuda")
    w = torch.tensor([1.0], device="cuda")
    vl = torch.tensor([1], dtype=torch.int32, device="cuda")
    z[0, 1, 0, 0, 0] = float("nan")
    s, st, _ = launch(lib, z, goal, w, vl, "l1")
    torch.cuda.synchronize()
    check("masked_nan_ignored", bool(torch.isfinite(s).all()))
    z[0, 0, 0, 0, 0] = float("nan")
    s2, _, _ = launch(lib, z, goal, w, vl, "l1")
    torch.cuda.synchronize()
    check("valid_nan_propagates", bool(torch.isnan(s2).all()))
    return checks


def time_ms(fn, warmup=3, iters=20):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    st = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    en = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        st[i].record(); fn(); en[i].record()
    torch.cuda.synchronize()
    vals = [s.elapsed_time(e) for s, e in zip(st, en)]
    return statistics.median(vals), min(vals), max(vals)


def run_bench(lib, bench_batch=1024):
    torch.cuda.empty_cache()
    B, T, V, P, D = bench_batch, 5, 2, 300, 1664
    z = torch.randn(B, T, V, P, D, device="cuda", dtype=torch.float16)
    goal = torch.randn(V, P, D, device="cuda", dtype=torch.float16)
    w = torch.tensor([1.0, 0.5], device="cuda")
    vl = torch.full((B,), T, dtype=torch.int32, device="cuda")
    def run():
        return launch(lib, z, goal, w, vl, "l1", gamma=0.9)
    med, lo, hi = time_ms(run, warmup=3, iters=15)
    # eager reference: unfused abs/mean over z
    zf = z.float(); gf = goal.float()
    def eager():
        d = -(zf - gf[None, None]).abs().mean(dim=(-1, -2))
        return (d * w[None, None, :]).sum(dim=-1).sum(dim=-1)
    emed, _, _ = time_ms(eager, warmup=1, iters=3)
    compile_stats = {}
    try:
        compiled_eager = torch.compile(eager, fullgraph=True)
        cmed, _, _ = time_ms(compiled_eager, warmup=2, iters=5)
        compile_stats = {"torchcompile_median_ms": cmed, "speedup_vs_torch_compile": cmed / med}
    except Exception as exc:
        compile_stats = {"torchcompile_error": f"{type(exc).__name__}: {exc}"}
    rw_gb = z.numel() * 2 / 1e9
    return {"B": B, "T": T, "V": V, "P": P, "D": D, "dtype": "float16",
            "median_ms": med, "min_ms": lo, "max_ms": hi,
            "eager_median_ms": emed, "speedup": emed / med,
            **compile_stats,
            "rw_gb": rw_gb, "eff_gbps": rw_gb / (med / 1000.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=str(ROOT / "build" / "libtraj_risk_reduce.so"))
    ap.add_argument("--sanitizer-only", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bench-batch", type=int, default=1024)
    ap.add_argument("--out-json", default=str(ROOT / "k2_gb10.json"))
    args = ap.parse_args()
    lib = load_lib(Path(args.so))
    print("Loaded:", lib.branchrt_traj_risk_version().decode())
    checks = run_parity(lib, compact=args.sanitizer_only)
    payload = {"version": lib.branchrt_traj_risk_version().decode(), "checks": checks,
               "passed": sum(c["pass"] for c in checks), "total": len(checks),
               "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    if args.bench and not args.sanitizer_only:
        payload["bench"] = run_bench(lib, bench_batch=args.bench_batch)
    Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Parity {payload['passed']}/{payload['total']} -> {args.out_json}")
    return 0 if payload["passed"] == payload["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
