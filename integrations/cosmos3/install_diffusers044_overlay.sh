#!/usr/bin/env bash
# Install the Cosmos3 diffusers 0.44.0 dependency overlay without mutating the
# primary ~/AIMSgeneral/venv/cosmos3 environment. Intended for DGX Spark.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${COSMOS3_DIFFUSERS044_TARGET:-$HOME/AIMSgeneral/vendor/diffusers044-py311}"
PYTHON_BIN="${COSMOS3_PYTHON:-$HOME/AIMSgeneral/venv/cosmos3/bin/python}"
UV_BIN="${UV_BIN:-$HOME/.local/bin/uv}"
REQS="$SCRIPT_DIR/requirements-diffusers044-overlay.txt"

if [[ ! -x "$UV_BIN" ]]; then
  echo "uv not found/executable at $UV_BIN" >&2
  exit 2
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python not found/executable at $PYTHON_BIN" >&2
  exit 2
fi

mkdir -p "$(dirname "$TARGET")"
"$UV_BIN" pip install --python "$PYTHON_BIN" --target "$TARGET" -r "$REQS"

PYTHONPATH="$TARGET" "$PYTHON_BIN" - <<'PY'
import sys
import diffusers
import huggingface_hub
import transformers

expected = {
    "diffusers": "0.44.0",
    "huggingface_hub": "2.8.0",
    "transformers": "5.27.1",
}
actual = {
    "diffusers": diffusers.__version__,
    "huggingface_hub": huggingface_hub.__version__,
    "transformers": transformers.__version__,
}
if actual != expected:
    raise SystemExit(f"overlay version mismatch: expected={expected} actual={actual}")
print(
    "Cosmos3 diffusers overlay OK:",
    f"python={sys.version.split()[0]}",
    *(f"{k}={v}" for k, v in actual.items()),
    f"diffusers_origin={diffusers.__file__}",
)
PY
