"""Machine checks for frozen BranchRT verification evidence artifacts.

These tests intentionally validate immutable report payloads. They do not rerun
GPU work; they prove that the archived evidence is complete, internally
consistent, hash-verifiable, and free of accidental environment/secret capture.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

# Repo-path literals are deliberate: they make the evidence-to-test mapping
# explicit for both reviewers and gstack pregate's literal test-lane discovery.
ROPE_V3_REPORTS = [
    "reports/rope/gb10_rope_v3_initcheck.json",
    "reports/rope/gb10_rope_v3_memcheck.json",
    "reports/rope/gb10_rope_v3_racecheck.json",
    "reports/rope/gb10_rope_v3_synccheck.json",
]
RUST_WORKSPACE_MANIFEST = "reports/rust_workspace_sha256.local.txt"
AXIAL_PROVENANCE = (
    "crates/branchrt-kernels/axial-rope-kv-rs/reports/"
    "axial_rope_provenance_gb10_20261231T073728Z.json"
)
AXIAL_KERNEL_FILES = [
    "crates/branchrt-kernels/axial-rope-kv-rs/benchmarks/benchmark.py",
    "crates/branchrt-kernels/axial-rope-kv-rs/build_spark.sh",
    "crates/branchrt-kernels/axial-rope-kv-rs/cuda/axial_rope_kv.cu",
    "crates/branchrt-kernels/axial-rope-kv-rs/reports/axial_rope_provenance_gb10_20261231T072438Z.json",
    "crates/branchrt-kernels/axial-rope-kv-rs/reports/axial_rope_provenance_gb10_20261231T073728Z.json",
    "crates/branchrt-kernels/axial-rope-kv-rs/reports/axial_rope_provenance_gb10_20261231T073728Z.json.sha256",
    "crates/branchrt-kernels/axial-rope-kv-rs/verify_spark.py",
]

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_MAX_ABS = re.compile(r"^max_abs=([0-9]+(?:\.[0-9]+)?e[+-][0-9]+)$")


def _load_json(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def _assert_no_sensitive_keys(value, path: str = "$") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            lowered = key.lower()
            assert lowered not in {"env", "environment", "token", "password", "secret"}, (
                f"sensitive-looking key {path}.{key}"
            )
            _assert_no_sensitive_keys(child, f"{path}.{key}")
    elif isinstance(value, list):
        for i, child in enumerate(value):
            _assert_no_sensitive_keys(child, f"{path}[{i}]")


def test_gb10_rope_v3_sanitizer_reports_are_complete_and_consistent() -> None:
    payloads = []
    expected_names = {
        "ptr_table_float32_biasFalse",
        "ptr_table_float16_biasFalse",
        "ring_pos_sentinel_skip",
    }
    for rel in ROPE_V3_REPORTS:
        payload = _load_json(rel)
        assert set(payload) == {"version", "checks", "passed", "total", "gpu", "torch"}
        assert payload["version"] == "branchrt-fused-axial-rope-kv 0.1.0 (cuda-13.0)"
        assert payload["gpu"] == "NVIDIA GB10"
        assert payload["torch"] == "2.11.0+cu130"
        assert payload["passed"] == payload["total"] == len(payload["checks"]) == 3
        assert {check["name"] for check in payload["checks"]} == expected_names
        for check in payload["checks"]:
            assert set(check) == {"name", "pass", "detail"}
            assert check["pass"] is True
            assert isinstance(check["detail"], str)
            match = _MAX_ABS.match(check["detail"])
            if match:
                assert float(match.group(1)) < 1e-3, f"{rel}:{check['name']} parity drift"
        _assert_no_sensitive_keys(payload)
        payloads.append(payload)

    # The four sanitizer wrappers record the same compact parity harness. Byte-level
    # identity is not required, but semantic drift between their archived payloads is.
    assert payloads[1:] == payloads[:-1]


def test_axial_rope_provenance_and_sha256_sidecar_are_verifiable() -> None:
    path = REPO_ROOT / AXIAL_PROVENANCE
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["passed"] == payload["total"] == len(payload["checks"]) == 7
    assert all(check["pass"] is True for check in payload["checks"])
    assert payload["gpu"] == "NVIDIA GB10"
    assert payload["torch"] == "2.11.0+cu130"

    bench = payload["bench"]
    assert bench["benchmark_schema"] == "hoisted_device_pointer_tables_v1"
    assert bench["warmup"] == 5 and bench["iters"] == 20
    assert bench["median_ms"] > 0 and bench["eff_gbps"] > 0
    assert bench["pointer_tables"] == {
        "table_count": 5,
        "hoisted_outside_timed_loop": True,
        "device_tensor_construction_in_timed_loop": False,
    }
    assert "scalar two-element loads/stores" in bench["residual_kernel_caveat"]
    assert "not comparable" in bench["legacy_unfair_comparison_notice"]

    prov = bench["provenance"]
    assert prov["schema"] == "gatekeeper_provenance_v1"
    datetime.strptime(prov["generated_utc"], "%Y-%m-%dT%H:%M:%S.%fZ")
    assert prov["git_rev"] == "202d2a9fb2bf1f4b0e8fd5c6d7021f1d8a7f3060"
    assert prov["git_provenance_source"] == "controlled_env"
    assert prov["toolchain"] == "python-3.12.3+torch-2.11.0+cu130"
    assert prov["cuda_ver"] == "13.0"
    assert prov["arch"] == "sm_121"
    assert prov["seed"] == prov["benchmark_seed"] == bench["benchmark_seed"] == 0
    assert prov["model_id"] == "axial-rope-kv-rs"
    assert prov["gpu"]["name"] == "NVIDIA GB10"
    assert prov["gpu"]["capability"] == "sm_121"
    assert _HEX64.fullmatch(prov["kernel_so_sha256"])
    assert payload["version"] == prov["kernel_version"]
    assert "sm_121a" in payload["version"]
    _assert_no_sensitive_keys(payload)

    sidecar = path.with_suffix(path.suffix + ".sha256").read_text(encoding="ascii").strip()
    side_hash, side_name = sidecar.split(None, 1)
    assert _HEX64.fullmatch(side_hash)
    assert side_name == path.name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == side_hash


def test_axial_rope_spark_entrypoints_keep_arch_and_benchmark_contract() -> None:
    for rel in AXIAL_KERNEL_FILES:
        assert (REPO_ROOT / rel).is_file(), f"missing axial-RoPE contract file: {rel}"

    build = (REPO_ROOT / AXIAL_KERNEL_FILES[1]).read_text(encoding="utf-8")
    assert 'NVCC="/usr/local/cuda-13.0/bin/nvcc"' in build
    assert 'ARCH="${ARCH:-sm_121a}"' in build
    assert '-arch="${ARCH}"' in build
    assert "-shared" in build and "-Xcompiler -fPIC" in build

    wrapper = (REPO_ROOT / AXIAL_KERNEL_FILES[0]).read_text(encoding="utf-8")
    assert "import verify_spark" in wrapper
    assert "verify_spark.run_bench" in wrapper
    assert '"track": "cuda-cxx-fallback"' in wrapper

    harness = (REPO_ROOT / AXIAL_KERNEL_FILES[6]).read_text(encoding="utf-8")
    assert 'BENCH_SCHEMA = "hoisted_device_pointer_tables_v1"' in harness
    assert "BENCH_WARMUP = 5" in harness
    assert "BENCH_ITERS = 20" in harness
    assert "device pointer tables are prepared once outside the measured closure" in harness

    cuda = (REPO_ROOT / AXIAL_KERNEL_FILES[2]).read_text(encoding="utf-8")
    assert 'extern "C"' in cuda
    assert "branchrt_axial_rope_version" in cuda
    assert "0xffffffff" in cuda  # ring-position sentinel guard

    older = _load_json(AXIAL_KERNEL_FILES[3])
    assert older["passed"] == older["total"] == len(older["checks"]) == 7
    assert all(check["pass"] is True for check in older["checks"])
    assert older["gpu"] == "NVIDIA GB10"
    assert older["torch"] == "2.11.0+cu130"
    assert older["bench"]["benchmark_schema"] == "hoisted_device_pointer_tables_v1"


def test_rust_workspace_copy_manifest_is_safe_complete_and_well_formed() -> None:
    lines = (REPO_ROOT / RUST_WORKSPACE_MANIFEST).read_text(encoding="ascii").splitlines()
    assert len(lines) == 78

    entries: list[tuple[str, str]] = []
    for line in lines:
        digest, rel = line.split("  ", 1)
        assert _HEX64.fullmatch(digest), f"bad digest in manifest line: {line}"
        assert rel and not rel.startswith(("/", "\\")) and ":" not in rel
        assert "\\" not in rel and not rel.startswith("../") and "/../" not in rel
        assert rel in {"Cargo.lock", "Cargo.toml", "rust-toolchain.toml"} or rel.startswith("crates/")
        lowered = rel.lower()
        assert ".sync_tmp" not in lowered
        assert not any(part in lowered for part in (".env", ".pem", ".key", "token", "secret"))
        entries.append((digest, rel))

    paths = [rel for _, rel in entries]
    assert len(paths) == len(set(paths)), "duplicate manifest path"
    for required in (
        "Cargo.lock",
        "Cargo.toml",
        "rust-toolchain.toml",
        "crates/branchrt-core/src/dtype.rs",
        "crates/branchrt-core/tests/core_contracts.rs",
        "crates/branchrt-mcp/src/bin/branchrt-mcp.rs",
    ):
        assert required in paths

    for _, rel in entries:
        assert (REPO_ROOT / rel).is_file(), f"manifest path missing: {rel}"
