# `branchrt_kv_gather` — Hugging Face Kernels Extension Package

Self-contained `huggingface/kernel-builder` **edition 6** package for BranchRT K1 (`kv_slot_gather_scatter`).

## Layout

```text
branchrt_kv_gather/
├── build.toml                  # kernel-builder edition 6 manifest
├── flake.nix                   # Nix reproducible build entry point
├── CARD.md                     # HF Kernel Hub card with verified evidence
├── metadata.schema.json        # JSON Schema for build/<variant>/metadata.json
├── csrc/
│   └── kv_gather_scatter.cu    # synced from crates/branchrt-kernels/cuda/
├── torch-ext/
│   ├── registration.h          # dynamic TORCH_EXTENSION_NAME registration
│   ├── torch_binding.h         # C++ declarations
│   ├── torch_binding.cpp       # ATen bindings with fail-closed validation
│   └── branchrt_kv_gather/
│       └── __init__.py         # typed Python wrapper + constants + loader
└── scripts/
    ├── sync_sources.py         # keeps csrc/ byte-identical to canonical .cu
    └── generate_metadata.py    # generates & verifies SHA-256 metadata.json
```

## Usage

### From the Hugging Face Hub (once published)

```python
from kernels import get_kernel

kv = get_kernel("Ryukijano/branchrt-kv-gather", version=1)
print(kv.version())
```

### From a local build directory

```python
from pathlib import Path
from kernels import get_local_kernel

kv = get_local_kernel(Path("build"))
```

### Build & publish (requires Nix + `kernel-builder` + HF login)

```bash
python scripts/sync_sources.py --check
kernel-builder build-and-copy -L
python scripts/generate_metadata.py --variant-dir build/<variant> --verify
# Only when explicitly ready to publish:
# kernel-builder build-and-upload
```

## Local validation (no Nix / GPU required)

```bash
python scripts/sync_sources.py --check
pytest ../tests/test_hf_kernels_packaging.py -q
```
