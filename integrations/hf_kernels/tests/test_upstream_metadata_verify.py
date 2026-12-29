"""Regression tests verifying upstream huggingface/kernels Nix metadata validation."""

from __future__ import annotations

import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "branchrt_kv_gather"
SCRIPT = ROOT / "scripts" / "generate_metadata.py"


def _write_upstream_variant(variant_dir: Path, payload: bytes = b"hello world") -> dict:
    variant_dir.mkdir(parents=True, exist_ok=True)
    ext = variant_dir / "_extension.so"
    ext.write_bytes(payload)
    digest_b64 = base64.b64encode(hashlib.sha256(payload).digest()).decode("ascii")
    meta = {
        "id": "torch216-cu132-x86_64-linux",
        "name": "branchrt-kv-gather",
        "version": 1,
        "build-layout": "files",
        "kernels-minver": "0.11.0",
        "license": "Apache-2.0",
        "python-depends": [],
        "kernel-depends": [],
        "backend": {
            "type": "cuda",
            "archs": ["8.0", "8.9", "9.0", "12.0"],
        },
        "digest": {
            "algorithm": "sha256",
            "files": {
                "_extension.so": digest_b64,
            },
        },
        "provenance": {
            "kernel-builder": {"version": "0.17.0"},
        },
    }
    (variant_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def test_upstream_nix_metadata_passes_verify(tmp_path: Path) -> None:
    """Validates upstream huggingface/kernels metadata.json + base64 SHA-256 digests."""
    variant = tmp_path / "torch216-cu132-x86_64-linux"
    meta = _write_upstream_variant(variant)
    # Exact digest vector from huggingface/kernels kernels-common/src/digest.rs
    assert meta["digest"]["files"]["_extension.so"] == "uU0nuZNNPgilLlLX2n2r+sSE7+N6U4DukIj3rOLvzek="

    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--variant-dir", str(variant), "--verify"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_upstream_nix_metadata_detects_tamper(tmp_path: Path) -> None:
    """Detects modified artifact bytes against upstream base64 SHA-256 digest."""
    variant = tmp_path / "torch216-cu132-x86_64-linux"
    _write_upstream_variant(variant, b"hello world")
    (variant / "_extension.so").write_bytes(b"corrupted bytes")

    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--variant-dir", str(variant), "--verify"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "digest mismatch" in (proc.stdout + proc.stderr)
