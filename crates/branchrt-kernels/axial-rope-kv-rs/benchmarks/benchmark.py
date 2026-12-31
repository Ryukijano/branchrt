#!/usr/bin/env python3
"""HF-kernels-style benchmark entry point for axial-rope-kv-rs.

Thin wrapper around ../verify_spark.py --bench (the authoritative harness).
Run on spark-1240:
    ~/aimsenv/bin/python benchmarks/benchmark.py [--out bench.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import verify_spark  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=str(ROOT / "build" / "libaxial_rope_kv.so"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "bench_gb10.json"))
    args = ap.parse_args()

    lib = verify_spark.load_lib(Path(args.so))
    print("Loaded:", lib.branchrt_axial_rope_version().decode())
    bench = verify_spark.run_bench(lib, so_path=Path(args.so))
    payload = {
        "kernel": "axial-rope-kv-rs",
        "track": "cuda-cxx-fallback",
        "version": lib.branchrt_axial_rope_version().decode(),
        "bench": bench,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(bench, indent=2))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
