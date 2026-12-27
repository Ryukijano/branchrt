# Kernel Hub test scaffold — mirrors reference/test_kv_gather_scatter_ref.py.
# Requires torch + the built kernel .so/.wheel; skipped automatically on
# machines without them (e.g. pre-publish on Spark).
import ctypes
import os

import pytest

torch = pytest.importorskip("torch")

LIB = os.environ.get("KV_GATHER_LIB", "")


def _load():
    if LIB and os.path.exists(LIB) and torch.cuda.is_available():
        return ctypes.CDLL(LIB)
    return None


lib = _load()
pytestmark = pytest.mark.skipif(lib is None, reason="kernel shared lib not built")


def test_placeholder_identity():
    """Placeholder until the tvm-ffi binding is wired; real suite lives in
    ../reference/test_kv_gather_scatter_ref.py (run against the compiled op)."""
    assert lib is not None
