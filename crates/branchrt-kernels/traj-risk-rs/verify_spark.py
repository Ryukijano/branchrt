#!/usr/bin/env python3
"""GB10 parity / sanitizer / benchmark harness for K2 Mode A fallback."""
from __future__ import annotations

import argparse
import ast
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

# Audit remediation constants: every timed path in run_bench must use the
# same input dtype, warmup count, and measured iteration count.
BENCH_WARMUP = 5
BENCH_ITERS = 20
BENCH_SCHEMA = "fair_fp16_input_cast_inside_timed_callable_v1"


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


def time_ms(fn, warmup=BENCH_WARMUP, iters=BENCH_ITERS):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    st = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    en = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        st[i].record(); fn(); en[i].record()
    torch.cuda.synchronize()
    vals = [s.elapsed_time(e) for s, e in zip(st, en)]
    return statistics.median(vals), min(vals), max(vals)


def latent_goal_score_eager(z, goal, weights, metric="l1", gamma=1.0, valid_len=None, eps=1e-8):
    """Vectorized PyTorch baseline with the same math contract as the kernel.

    The input tensors may be fp16/bf16/fp32.  Their fp32 conversion happens
    inside this callable on purpose: this whole callable is the timed eager or
    torch.compile region, so the baseline reads the same input dtype/bytes as
    the BranchRT kernel instead of reading a pre-materialized fp32 copy.
    """
    zf = z.float()
    gf = goal.float()
    if goal.ndim == 3:
        gf = gf[None, None]  # [1,1,V,P,D]
    elif goal.ndim == 4:
        gf = gf[:, None]  # [B,1,V,P,D]
    else:
        raise ValueError(f"goal must have rank 3 or 4, got {goal.ndim}")

    if metric == "l1":
        step = -(zf - gf).abs().mean(dim=(-2, -1))
    elif metric == "l2":
        step = -((zf - gf) ** 2).mean(dim=(-2, -1))
    elif metric == "cosine":
        dot = (zf * gf).sum(dim=-1)
        denom = torch.clamp(zf.norm(dim=-1) * gf.norm(dim=-1), min=eps)
        step = (dot / denom).mean(dim=-1)
    else:
        raise ValueError(metric)

    t_len = z.shape[1]
    if valid_len is not None:
        t_index = torch.arange(t_len, device=z.device)
        valid_t = t_index.unsqueeze(0) < valid_len.to(torch.long).unsqueeze(1)
        # Explicit predicated select: masked NaN/Inf values must not leak into
        # valid outputs through arithmetic multiplication by zero.
        step = torch.where(valid_t.unsqueeze(-1), step, torch.zeros_like(step))

    t_index_f = torch.arange(t_len, device=z.device, dtype=torch.float32)
    discounts = torch.pow(torch.full_like(t_index_f, float(gamma)), t_index_f)
    weighted_views = (step * weights.float().view(1, 1, -1)).sum(dim=-1)
    score = (weighted_views * discounts.view(1, -1)).sum(dim=-1)
    return score, step


def _top_level_function(tree, name):
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing top-level function {name}")


def validate_benchmark_source(source: str) -> None:
    """Static regression checks for the audit F1 benchmark contract."""
    tree = ast.parse(source)
    run_bench = _top_level_function(tree, "run_bench")
    baseline = _top_level_function(tree, "latent_goal_score_eager")
    casts = set()
    for node in ast.walk(baseline):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "float"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in {"z", "goal"}
        ):
            casts.add(node.func.value.id)
    if casts != {"z", "goal"}:
        raise AssertionError("baseline helper must cast z and goal inside the timed callable")

    # The legacy bug materialized zf/gf in run_bench before defining eager().
    # Permit those names only inside the timed helper itself, never in the
    # benchmark setup scope.
    for node in run_bench.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id in {"zf", "gf"}:
                    raise AssertionError("run_bench must not pre-materialize zf/gf outside eager")

    eager = next(
        (node for node in run_bench.body if isinstance(node, ast.FunctionDef) and node.name == "eager"),
        None,
    )
    if eager is None:
        raise AssertionError("run_bench must define one eager callable shared by eager/compile")
    semantic_ok = False
    for node in ast.walk(eager):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "latent_goal_score_eager"
        ):
            kws = {kw.arg for kw in node.keywords}
            semantic_ok = semantic_ok or {"metric", "gamma", "valid_len"}.issubset(kws)
    if not semantic_ok:
        raise AssertionError("benchmark eager callable must pass metric, gamma, and valid_len")

    compile_ok = False
    for node in ast.walk(run_bench):
        if isinstance(node, ast.Try):
            raise AssertionError("torch.compile failures must propagate; do not catch them in run_bench")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "compile"
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "eager"
        ):
            compile_ok = True
    if not compile_ok:
        raise AssertionError("torch.compile must compile the same eager callable")

    timed_calls = [
        node for node in ast.walk(run_bench)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "time_ms"
    ]
    if len(timed_calls) != 3:
        raise AssertionError(f"expected exactly 3 timed benchmark paths, found {len(timed_calls)}")
    for call in timed_calls:
        kws = {kw.arg: kw.value for kw in call.keywords}
        for key, const in (("warmup", "BENCH_WARMUP"), ("iters", "BENCH_ITERS")):
            value = kws.get(key)
            if not (isinstance(value, ast.Name) and value.id == const):
                raise AssertionError(f"every timed path must use {key}={const}")


def run_self_test() -> int:
    """CPU-only validation for Windows/CI hosts without a CUDA device or .so."""
    validate_benchmark_source(Path(__file__).read_text(encoding="utf-8"))
    if BENCH_WARMUP < 5 or BENCH_ITERS < 20:
        raise AssertionError("benchmark warmup/iteration counts regressed below audit minimums")

    device = torch.device("cpu")
    for metric in ("l1", "l2", "cosine"):
        for dtype in (torch.float32, torch.float16):
            torch.manual_seed(123)
            z = torch.randn(2, 3, 2, 4, 5, device=device).to(dtype)
            goal = torch.randn(2, 4, 5, device=device).to(dtype)
            weights = torch.tensor([1.0, 0.5], device=device)
            valid_len = torch.tensor([2, 1], dtype=torch.int32, device=device)
            got_score, got_step = latent_goal_score_eager(
                z, goal, weights, metric=metric, gamma=0.83, valid_len=valid_len
            )
            ref_score, ref_step = latent_goal_score_ref(
                z, goal, weights, metric=metric, gamma=0.83, valid_len=valid_len
            )
            if not torch.allclose(got_score, ref_score, atol=2e-5, rtol=2e-5):
                raise AssertionError(f"{metric}/{dtype} score mismatch")
            if not torch.allclose(got_step, ref_step, atol=2e-5, rtol=2e-5):
                raise AssertionError(f"{metric}/{dtype} step mismatch")

    z = torch.randn(1, 2, 1, 2, 2, device=device)
    goal = torch.randn(1, 2, 2, device=device)
    weights = torch.tensor([1.0], device=device)
    valid_len = torch.tensor([1], dtype=torch.int32, device=device)
    z[0, 1, 0, 0, 0] = float("nan")
    score, step = latent_goal_score_eager(z, goal, weights, valid_len=valid_len)
    if not torch.isfinite(score).all() or not torch.isfinite(step).all():
        raise AssertionError("masked NaN leaked into eager baseline outputs")

    print("self-test PASS: CPU baseline semantics + static benchmark fairness checks")
    return 0


def run_bench(lib, bench_batch=1024):
    torch.cuda.empty_cache()
    B, T, V, P, D = bench_batch, 5, 2, 300, 1664
    z = torch.randn(B, T, V, P, D, device="cuda", dtype=torch.float16)
    goal = torch.randn(V, P, D, device="cuda", dtype=torch.float16)
    w = torch.tensor([1.0, 0.5], device="cuda")
    vl = torch.full((B,), T, dtype=torch.int32, device="cuda")
    def run():
        return launch(lib, z, goal, w, vl, "l1", gamma=0.9)
    med, lo, hi = time_ms(run, warmup=BENCH_WARMUP, iters=BENCH_ITERS)

    # Fair semantic baseline: the same fp16 z/goal tensors are read by eager
    # and torch.compile, casts happen inside the timed callable, and the
    # returned step tensor keeps the step_dist write in the measured work.
    def eager():
        return latent_goal_score_eager(z, goal, w, metric="l1", gamma=0.9, valid_len=vl)
    emed, elo, ehi = time_ms(eager, warmup=BENCH_WARMUP, iters=BENCH_ITERS)

    # Deliberately no exception capture here: a broken torch.compile baseline
    # makes the whole benchmark fail non-zero rather than emitting successful
    # parity/benchmark JSON with an embedded error string.
    compiled_eager = torch.compile(eager, fullgraph=True)
    cmed, clo, chi = time_ms(compiled_eager, warmup=BENCH_WARMUP, iters=BENCH_ITERS)

    z_input_bytes = z.numel() * z.element_size()
    unique_input_bytes = (
        z_input_bytes
        + goal.numel() * goal.element_size()
        + w.numel() * w.element_size()
        + vl.numel() * vl.element_size()
    )
    rw_gb = z_input_bytes / 1e9
    return {"B": B, "T": T, "V": V, "P": P, "D": D, "dtype": "float16",
            "benchmark_schema": BENCH_SCHEMA,
            "warmup": BENCH_WARMUP, "iters": BENCH_ITERS,
            "median_ms": med, "min_ms": lo, "max_ms": hi,
            "eager_median_ms": emed, "eager_min_ms": elo, "eager_max_ms": ehi,
            "speedup": emed / med,
            "speedup_definition": "fair fp16-input eager_median_ms / branchrt_median_ms",
            "torchcompile_median_ms": cmed, "torchcompile_min_ms": clo, "torchcompile_max_ms": chi,
            "speedup_vs_torch_compile": cmed / med,
            "speedup_vs_torch_compile_definition": "fair fp16-input torchcompile_median_ms / branchrt_median_ms",
            "baseline_input_dtype": str(z.dtype).replace("torch.", ""),
            "input_tensor_bytes_equal_for_all_timed_paths": True,
            "unique_input_tensor_bytes": unique_input_bytes,
            "input_traffic_note": (
                "Equality applies to external input tensor dtypes/unique bytes. "
                "Eager still materializes fp32 intermediates; torch.compile may fuse them."
            ),
            "baseline_semantics": {
                "casts_inside_timed_callable": True,
                "includes_gamma": True,
                "uses_valid_len": True,
                "writes_step_dist": True,
                "metric": "l1",
                "gamma": 0.9,
                "benchmark_valid_len": "all_T_full_horizon",
            },
            "legacy_unfair_comparison_notice": (
                "Archived pre-fix K2 eager/torch.compile comparisons are invalid and "
                "not comparable: they pre-materialized fp32 z/goal outside the timed "
                "region, omitted gamma/valid_len/step_dist semantics, and used "
                "non-uniform warmup/iteration counts."
            ),
            "rw_gb": rw_gb,
            "rw_gb_definition": "legacy effective-bandwidth metric counting only one fp16 z input stream, not total kernel or baseline traffic",
            "eff_gbps": rw_gb / (med / 1000.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=str(ROOT / "build" / "libtraj_risk_reduce.so"))
    ap.add_argument("--sanitizer-only", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bench-batch", type=int, default=1024)
    ap.add_argument("--out-json", default=str(ROOT / "k2_gb10.json"))
    ap.add_argument("--self-test", action="store_true",
                    help="run CPU/static benchmark-correctness checks without CUDA or the .so")
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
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
