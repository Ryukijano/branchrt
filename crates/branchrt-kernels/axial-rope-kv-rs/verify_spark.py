#!/usr/bin/env python3
"""GB10 parity / sanitizer / benchmark harness for fused axial RoPE + KV append."""
from __future__ import annotations

import argparse
import ast
import ctypes
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "reference"))
from axial_rope_kv_ref import fused_ref

DT = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}

# Keep benchmark timing uniform and make the harness-level fix explicit:
# device pointer tables are prepared once outside the measured closure.
BENCH_WARMUP = 5
BENCH_ITERS = 20
BENCH_SCHEMA = "hoisted_device_pointer_tables_v1"


def mem_available_gib() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1048576.0
    except OSError:
        pass
    return torch.cuda.mem_get_info()[0] / 1024**3


def _run_text(cmd, cwd=None):
    try:
        proc = subprocess.run(
            cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def git_provenance():
    """Controlled git provenance without embedding filenames or environment.

    Build machines sometimes receive a source snapshot without .git metadata.
    In that case the orchestrator may explicitly stamp the three controlled
    values below; arbitrary environment variables are never copied.
    """
    repo = ROOT.parents[2] if len(ROOT.parents) >= 3 else ROOT
    rev = _run_text(["git", "rev-parse", "HEAD"], cwd=repo)
    status = _run_text(["git", "status", "--porcelain"], cwd=repo)
    status_count = None if status is None else (0 if not status else len(status.splitlines()))
    source = "git"

    env_rev = os.environ.get("BRANCHRT_SOURCE_GIT_REV")
    if env_rev:
        rev = env_rev
        source = "controlled_env"
    env_dirty = os.environ.get("BRANCHRT_SOURCE_GIT_DIRTY")
    if env_dirty is not None:
        dirty = env_dirty.strip().lower() in {"1", "true", "yes"}
        source = "controlled_env"
    else:
        dirty = None if status_count is None else status_count != 0
    env_count = os.environ.get("BRANCHRT_SOURCE_GIT_STATUS_ENTRIES")
    if env_count is not None:
        try:
            status_count = int(env_count)
            source = "controlled_env"
        except ValueError:
            pass

    return {
        "git_rev": rev,
        "git_dirty": dirty,
        "git_status_entry_count": status_count,
        "git_provenance_source": source,
    }


def sha256_file(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def nvcc_version() -> str | None:
    candidates = [Path("/usr/local/cuda-13.0/bin/nvcc")]
    found = shutil.which("nvcc")
    if found:
        candidates.append(Path(found))
    for nvcc in candidates:
        if not nvcc.exists():
            continue
        out = _run_text([str(nvcc), "--version"])
        if out:
            for line in out.splitlines():
                if "release" in line:
                    return line.strip()
            return out.splitlines()[-1].strip()
    return None


def benchmark_provenance(kernel_version: str, so_path: Path | None = None, seed: int = 0) -> dict:
    """Benchmark-artifact provenance using only controlled, non-secret fields.

    `gatekeeper_provenance_v1` is the schema of record for Python benchmark
    artifacts. It is intentionally distinct from the smaller control-plane
    `Provenance` used in `branchrt.core.v0.1` traces. Dirty-tree metadata is a
    conservative qualifier, not a causal attribution: artifacts do not infer
    whether dirt came from this harness or unrelated source edits; snapshot
    builders must use the controlled stamping variables when `.git` is absent
    or when they can attest a clean source snapshot.
    """
    git = git_provenance()
    arch = "cpu"
    gpu = None
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        props = torch.cuda.get_device_properties(0)
        arch = f"sm_{major}{minor}"
        gpu = {
            "name": torch.cuda.get_device_name(0),
            "capability": arch,
            "total_memory_bytes": int(props.total_memory),
        }
    nvcc = nvcc_version()
    cuda_toolkit = torch.version.cuda
    if nvcc and "release " in nvcc:
        cuda_toolkit = nvcc.split("release ", 1)[1].split(",", 1)[0].strip()
    payload = {
        "schema": "gatekeeper_provenance_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        **git,
        # Canonical BranchRT Gatekeeper provenance fields (Blueprint §4.3).
        "git_rev": git["git_rev"] or "unknown",
        "toolchain": f"python-{platform.python_version()}+torch-{torch.__version__}",
        "cuda_ver": cuda_toolkit,
        "arch": arch,
        "seed": int(seed),
        "model_id": "axial-rope-kv-rs",
        # Controlled benchmark metadata that makes the canonical fields auditable.
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "nvcc": nvcc,
        "kernel_version": kernel_version,
        "benchmark_seed": seed,
    }
    if gpu is not None:
        payload["gpu"] = gpu
    if so_path is not None:
        path = Path(so_path)
        payload["kernel_so_sha256"] = sha256_file(path)
    return payload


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


def ptr_array(tensors, device="cuda"):
    if tensors is None:
        return None, None
    arr = torch.tensor([int(t.data_ptr()) for t in tensors], dtype=torch.int64, device=device)
    return arr, int(arr.data_ptr())


def prepare_ptr_arrays(qs, ks, qos, kos, caches, device="cuda"):
    """Build all device pointer tables once and retain their storage.

    The returned tuple is intentionally explicit instead of hidden inside the
    launch closure: callers must keep the first element alive while reusing the
    prebuilt addresses; source tensors must remain alive until launches synchronize.
    """
    arrays = []
    ptrs = []
    for tensors in (qs, ks, qos, kos, caches):
        arr, ptr = ptr_array(tensors, device=device)
        arrays.append(arr)
        ptrs.append(ptr)
    return tuple(arrays), tuple(ptrs)


def launch_prepped(lib, prepared_ptrs, L, cq, sq, ck, sk, bq, bk, ring_pos, B, Hq, Hkv, Nq, Nk, D, T, S, dtype):
    arrays, ptrs = prepared_ptrs
    if len(arrays) != 5 or len(ptrs) != 5:
        raise ValueError("prepared_ptrs must contain five pointer tables")
    pq, pk, po, pko, pc = ptrs
    stream = torch.cuda.current_stream().cuda_stream
    rc = lib.branchrt_axial_rope_kv_launch_ptrs(
        pq, pk, po, pko, pc,
        int(cq.data_ptr()), int(sq.data_ptr()), int(ck.data_ptr()), int(sk.data_ptr()),
        int(bq.data_ptr()) if bq is not None else None,
        int(bk.data_ptr()) if bk is not None else None,
        int(ring_pos.data_ptr()) if ring_pos is not None else None,
        L, B, Hq, Hkv, Nq, Nk, D, T, S, DT[dtype], stream,
    )
    if rc != 0:
        raise RuntimeError(f"kernel launch rc={rc}")
    return arrays


def launch(lib, qs, ks, qos, kos, caches, cq, sq, ck, sk, bq, bk, ring_pos, B, Hq, Hkv, Nq, Nk, D, T, S, dtype):
    prepared = prepare_ptr_arrays(qs, ks, qos, kos, caches)
    launch_prepped(lib, prepared, len(qs), cq, sq, ck, sk, bq, bk, ring_pos,
                   B, Hq, Hkv, Nq, Nk, D, T, S, dtype)
    return prepared[0]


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


def _top_level_function(tree, name):
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing top-level function {name}")


def validate_benchmark_source(source: str) -> None:
    """Static regression checks for the audit F5 benchmark contract."""
    tree = ast.parse(source)
    run_bench = _top_level_function(tree, "run_bench")
    run_fn = next(
        (node for node in run_bench.body if isinstance(node, ast.FunctionDef) and node.name == "run"),
        None,
    )
    if run_fn is None:
        raise AssertionError("run_bench must define a timed run closure")

    prep_ok = False
    for node in run_bench.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.lineno >= run_fn.lineno:
            continue
        for child in ast.walk(node):
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Name) and child.func.id == "prepare_ptr_arrays":
                prep_ok = True
    if not prep_ok:
        raise AssertionError("run_bench must prepare pointer tables before defining run")

    launch_ok = False
    for node in ast.walk(run_fn):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            if node.func.id in {"ptr_array", "prepare_ptr_arrays"}:
                raise AssertionError("timed run closure must not construct pointer tables")
            if node.func.id == "launch_prepped":
                launch_ok = True
        if isinstance(node.func, ast.Attribute) and node.func.attr in {"tensor", "item", "cpu", "numpy"}:
            raise AssertionError(f"timed run closure contains forbidden host/device operation .{node.func.attr}()")
    if not launch_ok:
        raise AssertionError("timed run closure must call launch_prepped")

    timed_calls = [
        node for node in ast.walk(run_bench)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "time_ms"
    ]
    if len(timed_calls) != 1:
        raise AssertionError(f"expected exactly one timed benchmark call, found {len(timed_calls)}")
    kws = {kw.arg: kw.value for kw in timed_calls[0].keywords}
    for key, const in (("warmup", "BENCH_WARMUP"), ("iters", "BENCH_ITERS")):
        value = kws.get(key)
        if not (isinstance(value, ast.Name) and value.id == const):
            raise AssertionError(f"benchmark must use {key}={const}")


def run_self_test() -> int:
    """CPU-only validation for Windows/CI hosts without a CUDA device or .so."""
    source = Path(__file__).read_text(encoding="utf-8")
    validate_benchmark_source(source)
    if "benchmark_provenance(" not in source or '"provenance": benchmark_provenance' not in source:
        raise AssertionError("benchmark artifacts must embed controlled Gatekeeper provenance")
    prov = benchmark_provenance("selftest-kernel-version", so_path=None, seed=0)
    for key in ("schema", "generated_utc", "git_rev", "toolchain", "cuda_ver", "arch", "seed", "model_id", "git_dirty", "python", "torch", "torch_cuda", "kernel_version", "benchmark_seed"):
        if key not in prov:
            raise AssertionError(f"provenance missing {key}")
    if prov["schema"] != "gatekeeper_provenance_v1":
        raise AssertionError("benchmark provenance schema-of-record mismatch")
    if set(prov) & {"env", "environment", "token", "password", "secret"}:
        raise AssertionError("provenance must not dump environment or secrets")
    if not isinstance(prov["git_rev"], str) or not prov["git_rev"]:
        raise AssertionError("canonical git_rev must be a non-empty string")
    if not isinstance(prov["seed"], int) or not isinstance(prov["toolchain"], str):
        raise AssertionError("canonical seed/toolchain types do not match Gatekeeper provenance")
    if not isinstance(prov["git_dirty"], (bool, type(None))):
        raise AssertionError("git_dirty must be boolean or unknown")
    if not isinstance(prov["git_status_entry_count"], (int, type(None))):
        raise AssertionError("git_status_entry_count must be an integer count or unknown")
    if prov["git_provenance_source"] not in {"git", "controlled_env"}:
        raise AssertionError("git provenance source must be controlled and explicit")

    device = torch.device("cpu")
    qs = [torch.randn(2, 3, device=device), torch.randn(2, 3, device=device)]
    ks = [torch.randn(2, 3, device=device), torch.randn(2, 3, device=device)]
    qos = [torch.empty_like(t) for t in qs]
    kos = [torch.empty_like(t) for t in ks]
    caches = [torch.zeros(1, device=device), torch.zeros(1, device=device)]
    arrays, ptrs = prepare_ptr_arrays(qs, ks, qos, kos, caches, device=device)
    if len(arrays) != 5 or len(ptrs) != 5:
        raise AssertionError("prepare_ptr_arrays returned the wrong table count")
    for layer, (arr, ptr) in enumerate(zip(arrays, ptrs)):
        if arr.dtype != torch.int64 or arr.device.type != "cpu":
            raise AssertionError(f"pointer table {layer} has wrong dtype/device")
        if int(arr.data_ptr()) != ptr:
            raise AssertionError(f"pointer table {layer} address mismatch")
    if int(arrays[0][0].item()) != int(qs[0].data_ptr()):
        raise AssertionError("prepared q pointer table does not preserve tensor addresses")

    # Small CPU reference smoke test, including ring wrap.  This exercises the
    # same math imported by the GPU parity harness without requiring CUDA.
    q = torch.randn(1, 1, 4, 4, device=device)
    k = torch.randn(1, 1, 4, 4, device=device)
    cq = torch.randn(4, 4, device=device)
    sq = torch.randn(4, 4, device=device)
    ck = torch.randn(4, 4, device=device)
    sk = torch.randn(4, 4, device=device)
    cache = torch.zeros(1, 1, 2, 2, 4, device=device)
    rp = torch.tensor([1], dtype=torch.int32, device=device)
    qo, ko, c_out = fused_ref(q, k, cq, sq, ck, sk, cache=cache, ring_pos=rp)
    if qo.shape != q.shape or ko.shape != k.shape or c_out.shape != cache.shape:
        raise AssertionError("CPU fused_ref shape mismatch")
    if not torch.equal(c_out[0, :, 1], ko[0, :, 0:2]) or not torch.equal(c_out[0, :, 0], ko[0, :, 2:4]):
        raise AssertionError("CPU fused_ref ring wrap mismatch")

    print("self-test PASS: CPU pointer-table/reference checks + static benchmark hoisting checks")
    return 0


def run_bench(lib, so_path=None, seed=0):
    if mem_available_gib() < 30:
        return {"skipped": f"low memory {mem_available_gib():.1f} GiB"}
    L, B, Hq, Hkv, N, D, T, S = 7, 128, 4, 4, 602, 128, 8, 602
    qs, ks, qos, kos, caches, cq, sq, ck, sk, _, _, rp = make_case(B,Hq,Hkv,N,N,D,T,S,L=L,dtype=torch.float16,seed=seed)
    prepared_ptrs = prepare_ptr_arrays(qs, ks, qos, kos, caches)
    def run():
        return launch_prepped(lib, prepared_ptrs, L, cq, sq, ck, sk, None, None, rp,
                              B, Hq, Hkv, N, N, D, T, S, torch.float16)
    # One untimed launch validates the prebuilt tables; prepared_ptrs keeps
    # their storage alive for all subsequent timed launches.
    run()
    med, lo, hi = time_ms(run, warmup=BENCH_WARMUP, iters=BENCH_ITERS)
    # bytes: q read + q_out write + k read + k_out write + cache write (one frame per token) per layer
    per_layer = 2 * B*Hq*N*D*2 + 2 * B*Hkv*N*D*2 + B*Hkv*N*D*2
    rw_gb = per_layer * L / 1e9
    return {"L": L, "B": B, "Hq": Hq, "Hkv": Hkv, "N": N, "D": D, "dtype": "float16",
            "benchmark_schema": BENCH_SCHEMA,
            "warmup": BENCH_WARMUP, "iters": BENCH_ITERS,
            "median_ms": med, "min_ms": lo, "max_ms": hi,
            "rw_gb": rw_gb, "eff_gbps": rw_gb / (med/1000.0),
            "pointer_tables": {
                "table_count": 5,
                "hoisted_outside_timed_loop": True,
                "device_tensor_construction_in_timed_loop": False,
            },
            "residual_kernel_caveat": (
                "This harness-only fix does not edit the CUDA kernel: scalar two-element "
                "loads/stores and runtime 64-bit div/mod indexing remain inside the "
                "kernel and require separate kernel-source optimization plus fresh measurements."
            ),
            "legacy_unfair_comparison_notice": (
                "Archived pre-fix RoPE timings allocated five CUDA pointer-table tensors "
                "inside every timed iteration and are not comparable with this schema."
            ),
            "benchmark_seed": seed,
            "provenance": benchmark_provenance(
                lib.branchrt_axial_rope_version().decode(), so_path=so_path, seed=seed
            ),
            "mem_available_gib": round(mem_available_gib(), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=str(ROOT / "build" / "libaxial_rope_kv.so"))
    ap.add_argument("--sanitizer-only", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--out-json", default=str(ROOT / "axial_rope_gb10.json"))
    ap.add_argument("--self-test", action="store_true",
                    help="run CPU/static benchmark-correctness checks without CUDA or the .so")
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    lib = load_lib(Path(args.so))
    print("Loaded:", lib.branchrt_axial_rope_version().decode())
    checks = run_parity(lib, compact=args.sanitizer_only)
    payload = {"version": lib.branchrt_axial_rope_version().decode(), "checks": checks,
               "passed": sum(c["pass"] for c in checks), "total": len(checks),
               "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    if args.bench and not args.sanitizer_only:
        payload["bench"] = run_bench(lib, so_path=Path(args.so))
    Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Parity {payload['passed']}/{payload['total']} -> {args.out_json}")
    if payload["passed"] != payload["total"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
