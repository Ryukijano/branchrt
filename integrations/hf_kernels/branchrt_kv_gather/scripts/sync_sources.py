#!/usr/bin/env python3
"""Keep self-contained HF Kernels CUDA sources synced with canonical BranchRT source.

Single source of truth:
    crates/branchrt-kernels/cuda/kv_gather_scatter.cu
Bundled HF Kernels copy (required because Nix/kernel-builder forbids `../` escapes):
    integrations/hf_kernels/branchrt_kv_gather/csrc/kv_gather_scatter.cu
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG_ROOT.parent.parent.parent

SOURCE_PAIRS = [
    (
        REPO_ROOT / "crates" / "branchrt-kernels" / "cuda" / "kv_gather_scatter.cu",
        PKG_ROOT / "csrc" / "kv_gather_scatter.cu",
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Sync or check HF Kernels CUDA sources.")
    ap.add_argument(
        "--check",
        action="store_true",
        help="Verify byte-for-byte SHA-256 parity without modifying files.",
    )
    args = ap.parse_args()

    failed = False
    for src, dst in SOURCE_PAIRS:
        if not src.exists():
            print(f"MISSING canonical source: {src}", file=sys.stderr)
            failed = True
            continue
        if args.check:
            if not dst.exists():
                print(f"MISSING bundled copy: {dst}", file=sys.stderr)
                failed = True
                continue
            src_hash = sha256_file(src)
            dst_hash = sha256_file(dst)
            if src_hash != dst_hash:
                print(
                    f"DRIFT detected: {dst} ({dst_hash[:12]}) != {src} ({src_hash[:12]}). "
                    "Run `python scripts/sync_sources.py`.",
                    file=sys.stderr,
                )
                failed = True
            else:
                print(f"OK {dst.relative_to(REPO_ROOT)} sha256={src_hash[:16]}...")
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            print(
                f"SYNCED {src.relative_to(REPO_ROOT)} -> {dst.relative_to(REPO_ROOT)} "
                f"sha256={sha256_file(dst)[:16]}..."
            )

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
