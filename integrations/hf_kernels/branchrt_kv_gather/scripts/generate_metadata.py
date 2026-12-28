#!/usr/bin/env python3
"""Generate and verify `huggingface/kernels` variant `metadata.json`.

Produces SHA-256 digests and provenance fields matching `metadata.schema.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

VALID_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
VALID_ARCH_RE = re.compile(r"^(sm_)?\d{2,3}[a-z]?$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head_commit(cwd: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(cwd), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def compute_digests(variant_dir: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for p in sorted(variant_dir.rglob("*")):
        if not p.is_file() or p.name == "metadata.json":
            continue
        rel = p.relative_to(variant_dir).as_posix()
        digests[rel] = f"sha256:{sha256_file(p)}"
    return digests


def build_metadata(
    *,
    variant_dir: Path,
    kernel_id: str,
    name: str,
    version: int,
    edition: int,
    license_id: str,
    backend: str,
    torch_version: str,
    cuda_version: str,
    arch: list[str],
    kernels_minver: str,
    source_commit: str | None,
    kernel_builder_commit: str | None,
) -> dict:
    if not VALID_ID_RE.match(kernel_id):
        raise ValueError(
            f"metadata id {kernel_id!r} must be a valid Python module identifier"
        )
    if version < 1:
        raise ValueError(f"version must be >= 1, got {version}")
    if edition < 1:
        raise ValueError(f"edition must be >= 1, got {edition}")
    if not arch:
        raise ValueError("arch list must not be empty")
    for a in arch:
        if not VALID_ARCH_RE.match(a):
            raise ValueError(f"invalid CUDA arch tag: {a!r}")
    if not variant_dir.is_dir():
        raise FileNotFoundError(f"variant directory does not exist: {variant_dir}")

    digests = compute_digests(variant_dir)
    if not digests:
        raise ValueError(f"variant directory contains no artifact files: {variant_dir}")

    return {
        "id": kernel_id,
        "name": name,
        "version": version,
        "edition": edition,
        "license": license_id,
        "backend": backend,
        "kernels-minver": kernels_minver,
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "arch": arch,
        "digest": digests,
        "provenance": {
            "source_commit": source_commit,
            "kernel_builder_commit": kernel_builder_commit,
        },
    }


def validate_metadata_file(variant_dir: Path) -> list[str]:
    """Validate `metadata.json` fields and verify all artifact SHA-256 digests."""
    meta_path = variant_dir / "metadata.json"
    if not meta_path.is_file():
        return [f"missing {meta_path}"]
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    errors: list[str] = []

    required = (
        "id",
        "name",
        "version",
        "edition",
        "license",
        "backend",
        "kernels-minver",
        "torch_version",
        "cuda_version",
        "arch",
        "digest",
        "provenance",
    )
    for key in required:
        if key not in data:
            errors.append(f"missing required key: {key}")
    if errors:
        return errors

    if not isinstance(data["id"], str) or not VALID_ID_RE.match(data["id"]):
        errors.append(f"invalid id: {data['id']!r}")
    if not isinstance(data["version"], int) or data["version"] < 1:
        errors.append(f"invalid version: {data['version']!r}")
    if not isinstance(data["arch"], list) or not data["arch"]:
        errors.append("arch must be a non-empty list")

    expected = compute_digests(variant_dir)
    recorded = data["digest"]
    if not isinstance(recorded, dict) or not recorded:
        errors.append("digest must be a non-empty mapping")
    else:
        for rel, exp_hash in expected.items():
            rec_hash = recorded.get(rel)
            if rec_hash != exp_hash:
                errors.append(f"digest mismatch for {rel}: {rec_hash} != {exp_hash}")
        extra = set(recorded) - set(expected)
        for rel in sorted(extra):
            errors.append(f"digest references missing file: {rel}")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate or verify HF Kernels metadata.json.")
    ap.add_argument("--variant-dir", type=Path, required=True)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--id", dest="kernel_id", default="branchrt_kv_gather")
    ap.add_argument("--name", default="branchrt_kv_gather")
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--edition", type=int, default=6)
    ap.add_argument("--license", dest="license_id", default="Apache-2.0 OR MIT")
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--kernels-minver", default="0.9.0")
    ap.add_argument("--torch-version", default="2.11.0")
    ap.add_argument("--cuda-version", default="13.0")
    ap.add_argument("--arch", nargs="+", default=["80", "86", "89", "90", "120", "121"])
    ap.add_argument("--source-commit", default=None)
    ap.add_argument("--kernel-builder-commit", default=None)
    args = ap.parse_args()

    if args.verify:
        errs = validate_metadata_file(args.variant_dir)
        if errs:
            for e in errs:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print(f"OK {args.variant_dir / 'metadata.json'}")
        return 0

    src_commit = args.source_commit or git_head_commit(Path(__file__).resolve().parent)
    meta = build_metadata(
        variant_dir=args.variant_dir,
        kernel_id=args.kernel_id,
        name=args.name,
        version=args.version,
        edition=args.edition,
        license_id=args.license_id,
        backend=args.backend,
        torch_version=args.torch_version,
        cuda_version=args.cuda_version,
        arch=args.arch,
        kernels_minver=args.kernels_minver,
        source_commit=src_commit,
        kernel_builder_commit=args.kernel_builder_commit,
    )
    out = args.variant_dir / "metadata.json"
    out.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
