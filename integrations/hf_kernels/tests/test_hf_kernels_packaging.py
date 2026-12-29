"""Packaging, schema, ABI-sync, and CI hygiene tests for BranchRT HF Kernels."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.9/3.10
    import tomli as tomllib  # type: ignore[no-redef]

REPO_ROOT = Path(__file__).resolve().parents[3]
HF_ROOT = REPO_ROOT / "integrations" / "hf_kernels"
PKG_DIR = HF_ROOT / "branchrt_kv_gather"
CANONICAL_CU = REPO_ROOT / "crates" / "branchrt-kernels" / "cuda" / "kv_gather_scatter.cu"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_repo_licenses_and_ci_present():
    mit = REPO_ROOT / "LICENSE-MIT"
    apache = REPO_ROOT / "LICENSE-APACHE"
    ci = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert mit.is_file() and "MIT License" in mit.read_text(encoding="utf-8")
    assert apache.is_file() and "Apache License" in apache.read_text(encoding="utf-8")
    assert ci.is_file()
    ci_text = ci.read_text(encoding="utf-8")
    assert "rust-workspace:" in ci_text
    assert "python-and-hf-kernels:" in ci_text
    assert "sync_sources.py --check" in ci_text
    assert "build-wheels:" in ci_text


def test_build_toml_edition6_contract_and_sources_exist():
    manifest_path = PKG_DIR / "build.toml"
    assert manifest_path.is_file()
    data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))

    general = data["general"]
    assert general["name"] == "branchrt-kv-gather"
    assert general["version"] == 1
    assert general["edition"] == 6
    assert general["license"] == "Apache-2.0 OR MIT"
    assert "cuda" in general["backends"]
    assert general["hub"]["repo-id"] == "Ryukijano/branchrt-kv-gather"

    # Match license declaration with root Cargo.toml and pyproject.toml.
    root_cargo = tomllib.loads((REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    py_toml = tomllib.loads(
        (REPO_ROOT / "crates" / "branchrt-py" / "pyproject.toml").read_text(encoding="utf-8")
    )
    assert general["license"] == root_cargo["workspace"]["package"]["license"]
    assert general["license"] == py_toml["project"]["license"]["text"]

    # Every declared source file must exist inside the self-contained package root.
    for rel in data["torch"]["src"]:
        assert not rel.startswith(".."), f"path escapes package root: {rel}"
        assert (PKG_DIR / rel).is_file(), f"missing torch src: {rel}"

    kcfg = data["kernel"]["branchrt_kv_gather"]
    assert kcfg["language"] == "cpp-cuda"
    assert "torch" in kcfg["depends"]
    for cap in kcfg["cuda-capabilities"]:
        assert re.fullmatch(r"\d+\.\d+[a-z]?", cap), f"bad cuda capability: {cap}"
    for rel in kcfg["src"]:
        assert not rel.startswith(".."), f"path escapes package root: {rel}"
        assert (PKG_DIR / rel).is_file(), f"missing kernel src: {rel}"


def test_sync_sources_check_passes_byte_identical():
    script = PKG_DIR / "scripts" / "sync_sources.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_torch_binding_uses_dynamic_namespace_and_covers_all_c_symbols():
    # `huggingface/kernels` kernel-builder generates `torch-ext/registration.h`
    # itself and fails if a checked-in copy already exists.
    assert not (PKG_DIR / "torch-ext" / "registration.h").exists()
    manifest_data = tomllib.loads((PKG_DIR / "build.toml").read_text(encoding="utf-8"))
    assert "torch-ext/registration.h" not in manifest_data["torch"]["src"]

    binding = (PKG_DIR / "torch-ext" / "torch_binding.cpp").read_text(encoding="utf-8")
    assert '#include "registration.h"' in binding
    assert "TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops)" in binding
    assert "REGISTER_EXTENSION(TORCH_EXTENSION_NAME)" in binding
    assert "TORCH_LIBRARY(branchrt" not in binding
    # Regression guard: CUDA launch_impl always reads 6 stride entries.
    assert "normalize_strides_6d(" in binding
    assert "std::array<int64_t, 6>" in binding

    # Every extern "C" entrypoint in canonical CUDA source must be declared in binding.
    cu_text = CANONICAL_CU.read_text(encoding="utf-8")
    extern_block = cu_text.split('extern "C" {', 1)[1].split('} // extern "C"', 1)[0]
    exported = re.findall(r"\b(kv_[a-zA-Z0-9_]+)\s*\(", extern_block)
    assert exported == [
        "kv_k1_version",
        "kv_k1_validate_indices",
        "kv_slot_gather_scatter_6d",
        "kv_slot_gather_scatter_ptrs",
    ]
    for sym in exported:
        assert f'ops.def(' in binding and sym in binding, f"missing binding for {sym}"


def test_python_wrapper_constants_match_cuda_header():
    mod = _load_module(
        "branchrt_kv_gather_test",
        PKG_DIR / "torch-ext" / "branchrt_kv_gather" / "__init__.py",
    )
    assert mod.is_compiled() is False
    with pytest.raises(RuntimeError, match="not built yet"):
        mod.version()

    cu_text = CANONICAL_CU.read_text(encoding="utf-8")
    expected_consts = {
        "MODE_IDENTITY": 0,
        "MODE_QUANT_I8_SYM": 1,
        "MODE_DEQUANT_I8_SYM": 2,
        "DTYPE_FP32": 0,
        "DTYPE_FP16": 1,
        "DTYPE_BF16": 2,
        "IDX_I32": 0,
        "IDX_I64": 1,
        "STATUS_OK": 0,
        "STATUS_BAD_ARG": 1,
        "STATUS_CUDA_ERR": 2,
        "STATUS_VALIDATOR_LIMIT": 3,
    }
    for name, val in expected_consts.items():
        assert getattr(mod, name) == val
        assert re.search(rf"constexpr\s+int\s+{name}\s*=\s*{val}\s*;", cu_text), (
            f"CUDA mismatch for {name}={val}"
        )


def test_metadata_generator_and_digest_verification(tmp_path: Path):
    gen = _load_module(
        "generate_metadata_test",
        PKG_DIR / "scripts" / "generate_metadata.py",
    )
    variant = tmp_path / "torch211-cu130-x86_64-linux"
    (variant / "branchrt_kv_gather").mkdir(parents=True)
    (variant / "branchrt_kv_gather" / "__init__.py").write_text("# wrapper\n", encoding="utf-8")
    (variant / "branchrt_kv_gather" / "_C.so").write_bytes(b"\x7fELFfake-binary")

    meta = gen.build_metadata(
        variant_dir=variant,
        kernel_id="branchrt_kv_gather",
        name="branchrt_kv_gather",
        version=1,
        edition=6,
        license_id="Apache-2.0 OR MIT",
        backend="cuda",
        torch_version="2.11.0",
        cuda_version="13.0",
        arch=["89", "90", "121"],
        kernels_minver="0.9.0",
        source_commit="abc123",
        kernel_builder_commit=None,
    )
    (variant / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    assert gen.validate_metadata_file(variant) == []

    # Verify tampering fails closed.
    (variant / "branchrt_kv_gather" / "_C.so").write_bytes(b"\x7fELFtampered")
    errs = gen.validate_metadata_file(variant)
    assert any("digest mismatch" in e for e in errs)

    # Verify invalid Python module id fails closed.
    with pytest.raises(ValueError, match="valid Python module identifier"):
        gen.build_metadata(
            variant_dir=variant,
            kernel_id="branchrt-kv-gather",  # hyphen invalid!
            name="branchrt_kv_gather",
            version=1,
            edition=6,
            license_id="Apache-2.0 OR MIT",
            backend="cuda",
            torch_version="2.11.0",
            cuda_version="13.0",
            arch=["90"],
            kernels_minver="0.9.0",
            source_commit=None,
            kernel_builder_commit=None,
        )

    # Verify schema file is valid JSON and defines the same required keys.
    schema = json.loads((PKG_DIR / "metadata.schema.json").read_text(encoding="utf-8"))
    assert set(schema["required"]) == set(meta.keys())
