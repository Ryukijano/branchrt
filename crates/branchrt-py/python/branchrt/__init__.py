"""BranchRT Python package.

The compiled extension (`branchrt._native`, built by Maturin with
`--features python`, abi3-py39) provides `Engine`, `CallbackEngine`,
`ModelHandle`, `StateHandle`, `ExecToken`, `RolloutResult`, `BranchError`,
`validate_dlpack_import`, `inspect_dlpack_capsule`, `validate_dlpack_capsule`,
`cuda_dlpack_available`, and `error_codes`.

The pure-Python helpers here (descriptor builders, error-code constants) work
without the extension so descriptor construction and tests can run on hosts
where the native module is not yet built.
"""

from __future__ import annotations

try:  # pragma: no cover - exercised in tests_py when built
    from ._native import (  # noqa: F401
        BranchError,
        CallbackEngine,
        Engine,
        ExecToken,
        ModelHandle,
        RolloutResult,
        StateHandle,
        cuda_dlpack_available,
        error_codes,
        inspect_dlpack_capsule,
        validate_dlpack_capsule,
        validate_dlpack_import,
    )

    _NATIVE_AVAILABLE = True
except ImportError:  # extension not built yet
    BranchError = None  # type: ignore[assignment]
    CallbackEngine = None  # type: ignore[assignment]
    Engine = None  # type: ignore[assignment]
    ExecToken = None  # type: ignore[assignment]
    ModelHandle = None  # type: ignore[assignment]
    RolloutResult = None  # type: ignore[assignment]
    StateHandle = None  # type: ignore[assignment]
    cuda_dlpack_available = None  # type: ignore[assignment]
    error_codes = None  # type: ignore[assignment]
    inspect_dlpack_capsule = None  # type: ignore[assignment]
    validate_dlpack_capsule = None  # type: ignore[assignment]
    validate_dlpack_import = None  # type: ignore[assignment]
    _NATIVE_AVAILABLE = False

# --- DLPack device codes (dlpack.h) ---
DL_CPU = 1
DL_CUDA = 2
DL_CUDA_HOST = 3
DL_CUDA_MANAGED = 13

# --- DLPack dtype codes ---
DL_INT = 0
DL_UINT = 1
DL_FLOAT = 2
DL_BFLOAT = 4
DL_BOOL = 6

DLPACK_FLAG_BITMASK_READ_ONLY = 1 << 0
DLPACK_FLAG_BITMASK_IS_COPIED = 1 << 1
DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED = 1 << 2

_DTYPE_TAGS = {
    "f64": (DL_FLOAT, 64),
    "f32": (DL_FLOAT, 32),
    "tf32": (DL_FLOAT, 32),
    "f16": (DL_FLOAT, 16),
    "bf16": (DL_BFLOAT, 16),
    "i64": (DL_INT, 64),
    "i32": (DL_INT, 32),
    "i16": (DL_INT, 16),
    "i8": (DL_INT, 8),
    "u8": (DL_UINT, 8),
    "bool": (DL_BOOL, 8),
}


def dlpack_desc(
    *,
    device_code: int = DL_CUDA,
    device_id: int = 0,
    dtype: str = "f16",
    shape,
    strides=None,
    byte_offset: int = 0,
    alignment: int = 16,
    read_only: bool = False,
) -> dict:
    """Builds a descriptor dict for `validate_dlpack_import`."""
    code, bits = _DTYPE_TAGS[dtype]
    return {
        "device_code": device_code,
        "device_id": device_id,
        "dtype_code": code,
        "dtype_bits": bits,
        "shape": list(shape),
        "strides": list(strides) if strides is not None else None,
        "byte_offset": byte_offset,
        "alignment": alignment,
        "read_only": read_only,
    }


def dlpack_expect(
    *,
    device_code: int = DL_CUDA,
    device_id: int = 0,
    dtype: str = "f16",
    min_alignment: int = 16,
) -> dict:
    """Builds the expectation dict for `validate_dlpack_import`."""
    code, bits = _DTYPE_TAGS[dtype]
    return {
        "device_code": device_code,
        "device_id": device_id,
        "dtype_code": code,
        "dtype_bits": bits,
        "min_alignment": min_alignment,
    }


from .api import (  # noqa: E402, F401
    VALID_BACKENDS,
    VALID_FIDELITIES,
    VALID_LAYERS,
    ComponentSchema,
    ModelInspection,
    OptimizationLayer,
    OptimizationPlan,
    OptimizedModel,
    StateSchemaSpec,
    WorldEngine,
    WorldStateRef,
    optimize,
)

__all__ = [
    "BranchError",
    "CallbackEngine",
    "Engine",
    "ExecToken",
    "ModelHandle",
    "RolloutResult",
    "StateHandle",
    "cuda_dlpack_available",
    "error_codes",
    "inspect_dlpack_capsule",
    "validate_dlpack_capsule",
    "validate_dlpack_import",
    "dlpack_desc",
    "dlpack_expect",
    "DL_CPU",
    "DL_CUDA",
    "DL_CUDA_HOST",
    "DL_CUDA_MANAGED",
    "DLPACK_FLAG_BITMASK_READ_ONLY",
    "_NATIVE_AVAILABLE",
    "ComponentSchema",
    "ModelInspection",
    "OptimizationLayer",
    "OptimizationPlan",
    "OptimizedModel",
    "StateSchemaSpec",
    "VALID_BACKENDS",
    "VALID_FIDELITIES",
    "VALID_LAYERS",
    "WorldEngine",
    "WorldStateRef",
    "optimize",
]
