"""Public 3-layer BranchRT Python API (honest capability & backend reporting).

Layers are strictly independent:
  1. ``model_acceleration`` — single-model ``optimize(...)`` with zero branching required.
  2. ``persistent_execution`` — persistent state layout / schema validation without forcing forks.
  3. ``branched_planning`` — ``WorldEngine`` (encode / fork / rollout / rank).

This module runs purely in Python even when ``branchrt._native`` is unbuilt. It
never silently fakes CUDA execution or claims unmeasured speedups: requesting
``backend="cuda"`` raises ``NotImplementedError`` until a real CUDA backend is
wired in, and ``optimize(...)`` reports ``measured_speedup=None`` and
``pass_through_eager=True`` whenever no native pass has been executed.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

try:
    from . import _NATIVE_AVAILABLE, CallbackEngine
except ImportError:  # pragma: no cover - defensive when imported standalone
    _NATIVE_AVAILABLE = False
    CallbackEngine = None

VALID_LAYERS: tuple[str, ...] = (
    "model_acceleration",
    "persistent_execution",
    "branched_planning",
)

VALID_FIDELITIES: tuple[str, ...] = (
    "validate",
    "exact",
    "approximate",
)

VALID_BACKENDS: tuple[str, ...] = (
    "auto",
    "cuda",
    "native",
    "schema",
    "mock",
)

VALID_PRECISIONS: tuple[str, ...] = (
    "auto",
    "f32",
    "fp32",
    "f16",
    "fp16",
    "bf16",
    "tf32",
    "fp8_e4m3",
    "fp8_e5m2",
)

VALID_COMPONENT_KINDS: tuple[str, ...] = (
    "kv_cache",
    "latent_ring",
    "pose_action_state",
    "text_conditioning_kv",
    "active_noisy_chunk",
    "rng_state",
    "scheduler_step",
    "vae_conv_state",
    "custom",
)

VALID_PREFIX_INVARIANCE: tuple[str, ...] = (
    "exact_causal",
    "block_causal_committed",
    "non_shareable",
)

VALID_FORK_SEMANTICS: tuple[str, ...] = (
    "share_plus_append_paged",
    "rolling_window_indirection",
    "dense_snapshot",
)

_DTYPE_BYTE_SIZES: dict[str, int] = {
    "f64": 8,
    "i64": 8,
    "f32": 4,
    "fp32": 4,
    "tf32": 4,
    "i32": 4,
    "f16": 2,
    "fp16": 2,
    "bf16": 2,
    "i16": 2,
    "fp8_e4m3": 1,
    "fp8_e5m2": 1,
    "i8": 1,
    "u8": 1,
    "bool": 1,
}

# Canonical model-class token counts (must stay in sync with branchrt-core::schema).
ROBOJEPA_22M_TOKENS_PER_FRAME = 602
ROBOJEPA_22M_KV_PAGE_TOKENS = 16
ROBOJEPA_22M_PADDED_STRIDE = 608  # 38 * 16

VJEPA2_AC_VISUAL_PATCHES = 256  # 16 * 16
VJEPA2_AC_TOKENS_NO_EXTRINSICS = 258  # [a, s, x]
VJEPA2_AC_TOKENS_WITH_EXTRINSICS = 259  # [a, s, e, x]
VJEPA2_AC_KV_PAGE_TOKENS = 16

LEWM_PUSHT_TOKENS_PER_FRAME = 1  # [CLS]
LEWM_PUSHT_HISTORY_SIZE = 3
LEWM_PUSHT_LATENT_DIM = 192
LEWM_PUSHT_ACTION_DIM = 2


class OptimizationLayer:
    """Canonical optimization layer names matching ``branchrt_core::OptimizationLayer``."""

    MODEL_ACCELERATION = "model_acceleration"
    PERSISTENT_EXECUTION = "persistent_execution"
    BRANCHED_PLANNING = "branched_planning"

    ALL = VALID_LAYERS

    @staticmethod
    def requires_branching(layer: str) -> bool:
        """Returns ``True`` only for Layer 3 (``branched_planning``)."""
        if layer not in VALID_LAYERS:
            raise ValueError(f"invalid layer {layer!r}; expected one of {VALID_LAYERS}")
        return layer == OptimizationLayer.BRANCHED_PLANNING


def _next_aligned_tokens(tokens: int, page_tokens: int) -> int:
    if page_tokens <= 0:
        raise ValueError("page_tokens must be > 0")
    rem = tokens % page_tokens
    return tokens if rem == 0 else tokens + (page_tokens - rem)


def _dtype_nbytes(dtype: str) -> int:
    if dtype not in _DTYPE_BYTE_SIZES:
        raise ValueError(f"unsupported dtype {dtype!r}; expected one of {sorted(_DTYPE_BYTE_SIZES)}")
    return _DTYPE_BYTE_SIZES[dtype]


@dataclass(frozen=True)
class ModelInspection:
    """Lightweight non-allocating inspection summary of a candidate model."""

    is_callable: bool
    is_torch_module: bool
    model_type: str
    parameter_count: int | None = None
    detected_device: str | None = None


def _inspect_model(model: Any) -> ModelInspection:
    is_callable = callable(model)
    model_type = f"{type(model).__module__}.{type(model).__qualname__}"
    torch_mod = sys.modules.get("torch")
    is_torch_module = False
    param_count: int | None = None
    detected_device: str | None = None

    if torch_mod is not None:
        nn_module = getattr(getattr(torch_mod, "nn", None), "Module", None)
        if nn_module is not None and isinstance(model, nn_module):
            is_torch_module = True
            try:
                total = 0
                for param in model.parameters():
                    total += int(param.numel())
                    if detected_device is None and hasattr(param, "device"):
                        detected_device = str(param.device)
                param_count = total
            except Exception:
                param_count = None

    return ModelInspection(
        is_callable=is_callable,
        is_torch_module=is_torch_module,
        model_type=model_type,
        parameter_count=param_count,
        detected_device=detected_device,
    )


@dataclass(frozen=True)
class OptimizationPlan:
    """Explicit, honest plan returned by :func:`optimize`."""

    layer: str
    requested_hardware: str
    resolved_hardware: str
    requested_precision: str
    compile_requested: bool
    memory_budget_bytes: int | None
    fidelity: str
    native_backend_available: bool
    requires_branching: bool
    inspection: ModelInspection
    applied_passes: tuple[str, ...] = ()
    planned_passes: tuple[str, ...] = ()
    measured_speedup: float | None = None
    pass_through_eager: bool = True
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-friendly dictionary summary."""
        return {
            "layer": self.layer,
            "requested_hardware": self.requested_hardware,
            "resolved_hardware": self.resolved_hardware,
            "requested_precision": self.requested_precision,
            "compile_requested": self.compile_requested,
            "memory_budget_bytes": self.memory_budget_bytes,
            "fidelity": self.fidelity,
            "native_backend_available": self.native_backend_available,
            "requires_branching": self.requires_branching,
            "applied_passes": list(self.applied_passes),
            "planned_passes": list(self.planned_passes),
            "measured_speedup": self.measured_speedup,
            "pass_through_eager": self.pass_through_eager,
            "warnings": list(self.warnings),
            "inspection": {
                "is_callable": self.inspection.is_callable,
                "is_torch_module": self.inspection.is_torch_module,
                "model_type": self.inspection.model_type,
                "parameter_count": self.inspection.parameter_count,
                "detected_device": self.inspection.detected_device,
            },
        }


class OptimizedModel:
    """Thin wrapper returned by :func:`optimize`.

    Never silently claims GPU kernel speedup: when ``plan.pass_through_eager``
    is ``True``, calling this wrapper delegates directly to ``self.model``.
    """

    def __init__(self, model: Any, plan: OptimizationPlan) -> None:
        self.model = model
        self.plan = plan

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not self.plan.inspection.is_callable:
            raise TypeError(
                f"wrapped model of type {self.plan.inspection.model_type!r} is not callable"
            )
        return self.model(*args, **kwargs)

    def capabilities(self) -> dict[str, Any]:
        """Returns honest runtime capability flags for this wrapped model."""
        return {
            "layer": self.plan.layer,
            "requires_branching": self.plan.requires_branching,
            "native_backend_available": self.plan.native_backend_available,
            "pass_through_eager": self.plan.pass_through_eager,
            "applied_passes": list(self.plan.applied_passes),
            "planned_passes": list(self.plan.planned_passes),
            "measured_speedup": self.plan.measured_speedup,
            "real_cuda_kernels_executed": False,
        }

    def describe(self) -> dict[str, Any]:
        """Returns the full serializable optimization plan."""
        return self.plan.to_dict()


def _resolve_hardware(requested: str, inspection: ModelInspection) -> tuple[str, tuple[str, ...]]:
    warnings: list[str] = []
    if requested != "auto":
        return requested, tuple(warnings)
    if inspection.detected_device is not None:
        return inspection.detected_device, tuple(warnings)
    # Do not eagerly import torch/CUDA or allocate device memory during inspection.
    warnings.append(
        "hardware='auto' could not probe CUDA without importing/initializing torch; "
        "reporting resolved_hardware='unverified'."
    )
    return "unverified", tuple(warnings)


def optimize(
    model: Any,
    *,
    hardware: str = "auto",
    precision: str = "auto",
    compile: bool = True,
    memory_budget: int | None = None,
    fidelity: str = "validate",
    layer: str = "model_acceleration",
) -> OptimizedModel:
    """Builds an honest Layer-1/2/3 optimization wrapper around ``model``.

    By default targets ``layer="model_acceleration"``, which works independently
    without requiring persistent arenas or Layer-3 branching. No fake kernels are
    inserted and ``plan.measured_speedup`` remains ``None`` until benchmarked.
    """
    if layer not in VALID_LAYERS:
        raise ValueError(f"invalid layer {layer!r}; expected one of {VALID_LAYERS}")
    if fidelity not in VALID_FIDELITIES:
        raise ValueError(f"invalid fidelity {fidelity!r}; expected one of {VALID_FIDELITIES}")
    if precision not in VALID_PRECISIONS:
        raise ValueError(f"invalid precision {precision!r}; expected one of {VALID_PRECISIONS}")
    if not isinstance(hardware, str) or not hardware.strip():
        raise ValueError("hardware must be a non-empty string")
    if memory_budget is not None:
        if isinstance(memory_budget, bool) or not isinstance(memory_budget, int) or memory_budget <= 0:
            raise ValueError("memory_budget must be a positive integer byte count or None")

    inspection = _inspect_model(model)
    resolved_hw, hw_warnings = _resolve_hardware(hardware, inspection)
    warnings: list[str] = list(hw_warnings)

    planned: list[str] = []
    if compile:
        planned.append("compile_parity_gated")
    if precision not in ("auto", "f32", "fp32"):
        planned.append(f"precision_policy:{precision}")
    if layer == OptimizationLayer.MODEL_ACCELERATION:
        planned.append("layer1_single_model_only")
    elif layer == OptimizationLayer.PERSISTENT_EXECUTION:
        planned.append("layer2_persistent_state_layout")
    else:
        planned.append("layer3_branched_state_ir")

    if fidelity == "exact" and compile:
        warnings.append(
            "fidelity='exact' with compile=True requires parity verification against eager before claiming equivalence."
        )
    if not inspection.is_callable:
        warnings.append("model is not callable; OptimizedModel wraps metadata only.")

    warnings.append(
        "No native optimization pass was applied in this Python wrapper; "
        "execution passes through eagerly and measured_speedup is None."
    )

    plan = OptimizationPlan(
        layer=layer,
        requested_hardware=hardware,
        resolved_hardware=resolved_hw,
        requested_precision=precision,
        compile_requested=compile,
        memory_budget_bytes=memory_budget,
        fidelity=fidelity,
        native_backend_available=bool(_NATIVE_AVAILABLE),
        requires_branching=OptimizationLayer.requires_branching(layer),
        inspection=inspection,
        applied_passes=(),
        planned_passes=tuple(planned),
        measured_speedup=None,
        pass_through_eager=True,
        warnings=tuple(warnings),
    )
    return OptimizedModel(model=model, plan=plan)


@dataclass(frozen=True)
class ComponentSchema:
    """Pure-Python mirror of ``branchrt_core::StateComponentSpec``."""

    name: str
    kind: str
    dtype: str
    prefix_invariance: str
    fork_semantics: str
    bytes_per_branch: int
    shared_prefix_bytes: int = 0
    tokens_per_unit: int | None = None
    page_tokens: int | None = None
    padded_tokens_per_unit: int | None = None
    alignment: int = 16
    read_only_after_init: bool = False
    exact_page_aligned: bool = False

    def validate(self) -> None:
        """Validates component invariants; fails closed with ``ValueError``."""
        if not self.name.strip():
            raise ValueError("component name must not be empty")
        if self.kind not in VALID_COMPONENT_KINDS:
            raise ValueError(f"invalid component kind {self.kind!r}")
        _dtype_nbytes(self.dtype)
        if self.prefix_invariance not in VALID_PREFIX_INVARIANCE:
            raise ValueError(f"invalid prefix_invariance {self.prefix_invariance!r}")
        if self.fork_semantics not in VALID_FORK_SEMANTICS:
            raise ValueError(f"invalid fork_semantics {self.fork_semantics!r}")
        if self.alignment <= 0 or (self.alignment & (self.alignment - 1)) != 0:
            raise ValueError(f"alignment must be a positive power of two, got {self.alignment}")
        if self.bytes_per_branch < 0 or self.shared_prefix_bytes < 0:
            raise ValueError("byte sizes must be non-negative")

        # ActiveNoisyChunk must never be shareable mid-chunk.
        if self.kind == "active_noisy_chunk":
            if self.prefix_invariance != "non_shareable":
                raise ValueError("active_noisy_chunk must be non_shareable mid-chunk")
            if self.fork_semantics == "share_plus_append_paged":
                raise ValueError("active_noisy_chunk cannot use share_plus_append_paged mid-chunk")
            if self.read_only_after_init:
                raise ValueError("active_noisy_chunk cannot be read_only_after_init")

        if self.prefix_invariance == "non_shareable":
            if self.fork_semantics == "share_plus_append_paged":
                raise ValueError(
                    f"component {self.name!r} is non_shareable and cannot use share_plus_append_paged"
                )
            if self.shared_prefix_bytes > 0:
                raise ValueError(
                    f"component {self.name!r} is non_shareable and must have shared_prefix_bytes == 0"
                )
            if self.read_only_after_init:
                raise ValueError(
                    f"component {self.name!r} cannot be both non_shareable and read_only_after_init"
                )

        if self.kind == "text_conditioning_kv" and not self.read_only_after_init:
            raise ValueError(
                f"component {self.name!r} (text_conditioning_kv) must be read_only_after_init=True"
            )

        if self.bytes_per_branch == 0 and not (
            self.read_only_after_init and self.shared_prefix_bytes > 0
        ):
            raise ValueError(
                f"component {self.name!r} must have bytes_per_branch > 0 "
                "(or be read_only_after_init with shared_prefix_bytes > 0)"
            )

        if self.fork_semantics == "share_plus_append_paged":
            if self.page_tokens is None or self.page_tokens <= 0:
                raise ValueError(
                    f"component {self.name!r} share_plus_append_paged requires page_tokens > 0"
                )
            aligned = (
                self.tokens_per_unit is not None
                and self.tokens_per_unit > 0
                and self.tokens_per_unit % self.page_tokens == 0
            )
            if self.exact_page_aligned and not aligned:
                raise ValueError(
                    f"component {self.name!r} falsely claimed exact_page_aligned for "
                    f"tokens_per_unit={self.tokens_per_unit}, page_tokens={self.page_tokens}"
                )
            if self.padded_tokens_per_unit is not None:
                if self.tokens_per_unit is not None and self.padded_tokens_per_unit < self.tokens_per_unit:
                    raise ValueError(
                        f"component {self.name!r} padded_tokens_per_unit < tokens_per_unit"
                    )
                if self.padded_tokens_per_unit % self.page_tokens != 0:
                    raise ValueError(
                        f"component {self.name!r} padded_tokens_per_unit is not divisible by page_tokens"
                    )
            elif self.tokens_per_unit is not None and not aligned:
                raise ValueError(
                    f"component {self.name!r} tokens_per_unit={self.tokens_per_unit} is not "
                    f"divisible by page_tokens={self.page_tokens}; specify padded_tokens_per_unit"
                )
        elif self.exact_page_aligned:
            raise ValueError(
                f"component {self.name!r} cannot claim exact_page_aligned with {self.fork_semantics}"
            )


@dataclass(frozen=True)
class StateSchemaSpec:
    """Control-plane state schema metadata mirroring ``branchrt_core::StateSchema``."""

    model_name: str
    layer: str
    components: tuple[ComponentSchema, ...]

    def validate(self) -> None:
        """Validates schema structure and all component contracts."""
        if not self.model_name.strip():
            raise ValueError("model_name must not be empty")
        if self.layer not in VALID_LAYERS:
            raise ValueError(f"invalid layer {self.layer!r}")
        if not self.components:
            raise ValueError("state schema must declare at least one component")
        seen: set[str] = set()
        for comp in self.components:
            if comp.name in seen:
                raise ValueError(f"duplicate component name {comp.name!r}")
            seen.add(comp.name)
            comp.validate()

    def component(self, name: str) -> ComponentSchema:
        """Looks up a component by name or raises ``KeyError``."""
        for comp in self.components:
            if comp.name == name:
                return comp
        raise KeyError(f"component {name!r} not found in schema {self.model_name!r}")

    def has_shareable_prefix(self) -> bool:
        """Returns ``True`` if any component supports immutable prefix sharing."""
        return any(
            c.prefix_invariance != "non_shareable" and c.fork_semantics == "share_plus_append_paged"
            for c in self.components
        )

    def summary(self) -> dict[str, Any]:
        """Returns a JSON-serializable schema summary."""
        self.validate()
        return {
            "model_name": self.model_name,
            "layer": self.layer,
            "requires_branching": OptimizationLayer.requires_branching(self.layer),
            "has_shareable_prefix": self.has_shareable_prefix(),
            "shared_prefix_bytes": sum(c.shared_prefix_bytes for c in self.components),
            "components": [
                {
                    "name": c.name,
                    "kind": c.kind,
                    "dtype": c.dtype,
                    "prefix_invariance": c.prefix_invariance,
                    "fork_semantics": c.fork_semantics,
                    "bytes_per_branch": c.bytes_per_branch,
                    "shared_prefix_bytes": c.shared_prefix_bytes,
                    "tokens_per_unit": c.tokens_per_unit,
                    "page_tokens": c.page_tokens,
                    "padded_tokens_per_unit": c.padded_tokens_per_unit,
                    "read_only_after_init": c.read_only_after_init,
                    "exact_page_aligned": c.exact_page_aligned,
                }
                for c in self.components
            ],
        }

    @classmethod
    def robojepa_22m(cls, dtype: str = "f16") -> "StateSchemaSpec":
        """RoboJEPA-22M (602 tok/frame, padded KV stride 608 = 38 x 16)."""
        b_elem = _dtype_nbytes(dtype)
        bytes_per_frame = 2 * 7 * 4 * ROBOJEPA_22M_PADDED_STRIDE * 128 * b_elem
        schema = cls(
            model_name="robojepa-22m",
            layer=OptimizationLayer.BRANCHED_PLANNING,
            components=(
                ComponentSchema(
                    name="kv_cache",
                    kind="kv_cache",
                    dtype=dtype,
                    prefix_invariance="block_causal_committed",
                    fork_semantics="share_plus_append_paged",
                    bytes_per_branch=6 * bytes_per_frame,
                    shared_prefix_bytes=2 * bytes_per_frame,
                    tokens_per_unit=ROBOJEPA_22M_TOKENS_PER_FRAME,
                    page_tokens=ROBOJEPA_22M_KV_PAGE_TOKENS,
                    padded_tokens_per_unit=ROBOJEPA_22M_PADDED_STRIDE,
                    alignment=128,
                    exact_page_aligned=False,
                ),
                ComponentSchema(
                    name="pose_action_state",
                    kind="pose_action_state",
                    dtype="f32",
                    prefix_invariance="non_shareable",
                    fork_semantics="dense_snapshot",
                    bytes_per_branch=256,
                    alignment=16,
                ),
            ),
        )
        schema.validate()
        return schema

    @classmethod
    def vjepa2_ac(cls, has_extrinsics: bool = False, dtype: str = "bf16") -> "StateSchemaSpec":
        """V-JEPA 2-AC interleaved ``[a, s, (e), x]`` (258 or 259 tokens/unit, NOT 256)."""
        b_elem = _dtype_nbytes(dtype)
        tokens = VJEPA2_AC_TOKENS_WITH_EXTRINSICS if has_extrinsics else VJEPA2_AC_TOKENS_NO_EXTRINSICS
        padded = _next_aligned_tokens(tokens, VJEPA2_AC_KV_PAGE_TOKENS)
        # Structural sizing defaults (layers=12, kv_heads=16, head_dim=64).
        bytes_per_unit = 2 * 12 * 16 * padded * 64 * b_elem
        schema = cls(
            model_name="vjepa2-ac-ext" if has_extrinsics else "vjepa2-ac",
            layer=OptimizationLayer.BRANCHED_PLANNING,
            components=(
                ComponentSchema(
                    name="kv_cache",
                    kind="kv_cache",
                    dtype=dtype,
                    prefix_invariance="block_causal_committed",
                    fork_semantics="share_plus_append_paged",
                    bytes_per_branch=3 * bytes_per_unit,
                    shared_prefix_bytes=bytes_per_unit,
                    tokens_per_unit=tokens,
                    page_tokens=VJEPA2_AC_KV_PAGE_TOKENS,
                    padded_tokens_per_unit=padded,
                    alignment=128,
                    exact_page_aligned=False,
                ),
                ComponentSchema(
                    name="pose_action_state",
                    kind="pose_action_state",
                    dtype="f32",
                    prefix_invariance="non_shareable",
                    fork_semantics="dense_snapshot",
                    bytes_per_branch=256,
                    alignment=16,
                ),
            ),
        )
        schema.validate()
        return schema

    @classmethod
    def lewm_pusht(cls, dtype: str = "f16") -> "StateSchemaSpec":
        """LeWorldModel PushT (1 ``[CLS]`` token/frame, hist=3, Layer 1 standalone)."""
        latent_bytes = LEWM_PUSHT_HISTORY_SIZE * LEWM_PUSHT_LATENT_DIM * _dtype_nbytes(dtype)
        action_bytes = LEWM_PUSHT_HISTORY_SIZE * LEWM_PUSHT_ACTION_DIM * _dtype_nbytes("f32")
        schema = cls(
            model_name="lewm-pusht",
            layer=OptimizationLayer.MODEL_ACCELERATION,
            components=(
                ComponentSchema(
                    name="latent_ring",
                    kind="latent_ring",
                    dtype=dtype,
                    prefix_invariance="non_shareable",
                    fork_semantics="dense_snapshot",
                    bytes_per_branch=latent_bytes,
                    tokens_per_unit=LEWM_PUSHT_TOKENS_PER_FRAME,
                    padded_tokens_per_unit=LEWM_PUSHT_TOKENS_PER_FRAME,
                    alignment=16,
                ),
                ComponentSchema(
                    name="action_ring",
                    kind="pose_action_state",
                    dtype="f32",
                    prefix_invariance="non_shareable",
                    fork_semantics="dense_snapshot",
                    bytes_per_branch=action_bytes,
                    alignment=16,
                ),
            ),
        )
        schema.validate()
        return schema

    @classmethod
    def cosmos3_nano(cls, dtype: str = "bf16") -> "StateSchemaSpec":
        """Cosmos3-Nano / AR video diffusion 6-component snapshot metadata."""
        mib = 1024 * 1024
        schema = cls(
            model_name="cosmos3-nano",
            layer=OptimizationLayer.PERSISTENT_EXECUTION,
            components=(
                ComponentSchema(
                    name="und_text_kv",
                    kind="text_conditioning_kv",
                    dtype=dtype,
                    prefix_invariance="exact_causal",
                    fork_semantics="share_plus_append_paged",
                    bytes_per_branch=0,
                    shared_prefix_bytes=4 * mib,
                    page_tokens=16,
                    alignment=128,
                    read_only_after_init=True,
                ),
                ComponentSchema(
                    name="gen_clean_kv",
                    kind="kv_cache",
                    dtype=dtype,
                    prefix_invariance="block_causal_committed",
                    fork_semantics="share_plus_append_paged",
                    bytes_per_branch=32 * mib,
                    shared_prefix_bytes=0,
                    tokens_per_unit=256,
                    page_tokens=16,
                    padded_tokens_per_unit=256,
                    alignment=128,
                    exact_page_aligned=True,
                ),
                ComponentSchema(
                    name="active_noisy_chunk",
                    kind="active_noisy_chunk",
                    dtype=dtype,
                    prefix_invariance="non_shareable",
                    fork_semantics="dense_snapshot",
                    bytes_per_branch=8 * mib,
                    tokens_per_unit=256,
                    padded_tokens_per_unit=256,
                    alignment=128,
                    read_only_after_init=False,
                    exact_page_aligned=False,
                ),
                ComponentSchema(
                    name="rng_state",
                    kind="rng_state",
                    dtype="u8",
                    prefix_invariance="non_shareable",
                    fork_semantics="dense_snapshot",
                    bytes_per_branch=16,
                    alignment=16,
                ),
                ComponentSchema(
                    name="scheduler_step",
                    kind="scheduler_step",
                    dtype="u8",
                    prefix_invariance="non_shareable",
                    fork_semantics="dense_snapshot",
                    bytes_per_branch=16,
                    alignment=16,
                ),
                ComponentSchema(
                    name="vae_conv_state",
                    kind="vae_conv_state",
                    dtype=dtype,
                    prefix_invariance="non_shareable",
                    fork_semantics="dense_snapshot",
                    bytes_per_branch=2 * mib,
                    alignment=128,
                ),
            ),
        )
        schema.validate()
        return schema


@dataclass(frozen=True)
class WorldStateRef:
    """Opaque handle representing an encoded or forked world state."""

    state_id: str
    mode: str
    schema_name: str | None
    frozen: bool
    parent_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


_REQUIRED_CALLBACK_METHODS: tuple[str, ...] = (
    "encode",
    "fork_meta",
    "step_batch",
    "score_batch",
)


def _is_callback_adapter(model: Any) -> bool:
    return all(callable(getattr(model, name, None)) for name in _REQUIRED_CALLBACK_METHODS)


def _obs_to_specs(obs: Any) -> list[tuple[str, str, list[int]]]:
    if (
        isinstance(obs, Sequence)
        and not isinstance(obs, (str, bytes))
        and len(obs) > 0
        and all(
            isinstance(item, (tuple, list))
            and len(item) == 3
            and isinstance(item[0], str)
            and isinstance(item[1], str)
            and isinstance(item[2], Sequence)
            and not isinstance(item[2], (str, bytes))
            for item in obs
        )
    ):
        return [
            (name, dtype, [int(d) for d in shape])
            for name, dtype, shape in obs
        ]
    if isinstance(obs, Mapping):
        specs: list[tuple[str, str, list[int]]] = []
        for k, v in obs.items():
            if (
                isinstance(v, (tuple, list))
                and len(v) == 2
                and isinstance(v[0], str)
                and isinstance(v[1], Sequence)
                and not isinstance(v[1], (str, bytes))
            ):
                specs.append((str(k), v[0], [int(d) for d in v[1]]))
            else:
                specs.append((str(k), "f32", [1]))
        return specs or [("obs", "f32", [1])]
    return [("obs", "f32", [1])]


class WorldEngine:
    """Layer-3 branched-planning API surface with honest backend gating.

    Backend rules (fail closed, zero silent faking of GPU execution):
      - ``backend="cuda"``: raises ``NotImplementedError`` (real CUDA rollout
        engine is not yet wired into this Python API).
      - ``backend="native"``: raises ``RuntimeError`` when ``branchrt._native``
        is unbuilt, raises ``NotImplementedError`` when ``model`` does not
        implement the callback adapter contract (``encode``, ``fork_meta``,
        ``step_batch``, ``score_batch``), or runs in ``native_callback`` mode
        backed by ``CallbackEngine``.
      - ``backend="auto"`` / ``backend="schema"``: metadata & validation mode
        (``encode``/``fork`` track validated state metadata; ``rollout``/``rank``
        raise ``NotImplementedError``).
      - ``backend="mock"``: explicit synthetic CPU dry-run mode for contract
        tests only (always reports ``supports_real_gpu_rollout=False``).
    """

    def __init__(
        self,
        model: Any,
        *,
        state_schema: StateSchemaSpec | None = None,
        memory_budget: int | None = None,
        backend: str = "auto",
    ) -> None:
        if backend not in VALID_BACKENDS:
            raise ValueError(f"invalid backend {backend!r}; expected one of {VALID_BACKENDS}")
        if memory_budget is not None:
            if isinstance(memory_budget, bool) or not isinstance(memory_budget, int) or memory_budget <= 0:
                raise ValueError("memory_budget must be a positive integer byte count or None")
        if state_schema is not None:
            state_schema.validate()

        if backend == "cuda":
            raise NotImplementedError(
                "backend='cuda' is not yet implemented for WorldEngine; "
                "refusing to silently fall back to mock or schema mode."
            )

        self.model = model
        self.state_schema = state_schema
        self.memory_budget = memory_budget
        self.requested_backend = backend
        self._next_id = 1
        self._native_engine: Any = None
        self._state_handles: dict[str, Any] = {}

        if backend == "native":
            if not _NATIVE_AVAILABLE or CallbackEngine is None:
                raise RuntimeError(
                    "backend='native' requested but branchrt._native is not built; "
                    "refusing to silently fall back."
                )
            if not _is_callback_adapter(model):
                raise NotImplementedError(
                    "branchrt._native is loaded, but model does not implement the "
                    "callback adapter contract (callable encode, fork_meta, step_batch, "
                    "score_batch); refusing to silently fall back."
                )
            budget = memory_budget if memory_budget is not None else (1 << 30)
            model_id = (
                state_schema.model_name
                if state_schema is not None
                else getattr(model, "model_id", None)
            )
            if not isinstance(model_id, str) or not model_id.strip():
                model_id = None
            self.memory_budget = budget
            self._native_engine = CallbackEngine(model, budget, model_id=model_id)
            self._mode = "native_callback"
            self._warnings: tuple[str, ...] = (
                "Running in native_callback mode via branchrt._native.CallbackEngine; "
                "Python callbacks execute under Rust ledger/scheduler control (no real CUDA kernels).",
            )
        else:
            self._mode = "mock" if backend == "mock" else "schema"
            self._warnings = (
                (
                    "Running in explicit synthetic backend='mock' mode; no real GPU execution occurs.",
                )
                if self._mode == "mock"
                else (
                    "Running in metadata-only 'schema' mode; rollout() and rank() require an implemented backend.",
                )
            )

    def _alloc_id(self, prefix: str) -> str:
        ident = f"{prefix}-{self._next_id}"
        self._next_id += 1
        return ident

    def capabilities(self) -> dict[str, Any]:
        """Returns honest capability flags distinguishing schema, mock, native_callback, and CUDA."""
        return {
            "requested_backend": self.requested_backend,
            "mode": self._mode,
            "layer": OptimizationLayer.BRANCHED_PLANNING,
            "native_extension_available": bool(_NATIVE_AVAILABLE),
            "cuda_world_engine_implemented": False,
            "supports_real_gpu_rollout": False,
            "supports_mock_rollout": self._mode == "mock",
            "supports_native_callback_rollout": self._mode == "native_callback",
            "supports_prefix_share_metadata": (
                self.state_schema.has_shareable_prefix() if self.state_schema is not None else False
            ),
            "schema_name": self.state_schema.model_name if self.state_schema is not None else None,
            "memory_budget_bytes": self.memory_budget,
            "warnings": list(self._warnings),
        }

    def encode(self, obs: Any) -> WorldStateRef:
        """Encodes observation metadata (or delegates to native callback) into a frozen root state."""
        schema_name = self.state_schema.model_name if self.state_schema is not None else None
        if self._mode == "native_callback":
            obs_specs = _obs_to_specs(obs)
            handle = self._native_engine.create_state(obs_specs)
            state_id = f"state-{handle.id}"
            self._state_handles[state_id] = handle
            return WorldStateRef(
                state_id=state_id,
                mode=self._mode,
                schema_name=schema_name,
                frozen=True,
                parent_id=None,
                metadata={
                    "obs_type": type(obs).__name__,
                    "obs_specs": obs_specs,
                    "handle_id": handle.id,
                    "handle_gen": handle.generation,
                },
            )
        meta: dict[str, Any] = {"obs_type": type(obs).__name__}
        if isinstance(obs, Mapping):
            meta["obs_keys"] = sorted(str(k) for k in obs.keys())
        return WorldStateRef(
            state_id=self._alloc_id("state"),
            mode=self._mode,
            schema_name=schema_name,
            frozen=True,
            parent_id=None,
            metadata=meta,
        )

    def fork(self, state: WorldStateRef, *, count: int) -> list[WorldStateRef]:
        """Forks ``count`` branch references from a parent ``WorldStateRef``."""
        if not isinstance(state, WorldStateRef):
            raise TypeError("state must be a WorldStateRef returned by encode()")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError("count must be a positive integer")
        prefix_shared = (
            self.state_schema.has_shareable_prefix() if self.state_schema is not None else False
        )
        if self._mode == "native_callback":
            parent_handle = self._state_handles.get(state.state_id)
            if parent_handle is None:
                raise KeyError(f"unknown native state handle {state.state_id!r}")
            kid_handles = self._native_engine.fork_state(parent_handle, count)
            obs_specs = state.metadata.get("obs_specs", [("obs", "f32", [1])])
            refs: list[WorldStateRef] = []
            for idx, kh in enumerate(kid_handles):
                branch_id = f"branch-{kh.id}"
                self._state_handles[branch_id] = kh
                refs.append(
                    WorldStateRef(
                        state_id=branch_id,
                        mode=self._mode,
                        schema_name=state.schema_name,
                        frozen=False,
                        parent_id=state.state_id,
                        metadata={
                            "branch_index": idx,
                            "prefix_shared_metadata": prefix_shared,
                            "obs_specs": obs_specs,
                            "handle_id": kh.id,
                            "handle_gen": kh.generation,
                        },
                    )
                )
            return refs
        return [
            WorldStateRef(
                state_id=self._alloc_id("branch"),
                mode=self._mode,
                schema_name=state.schema_name,
                frozen=False,
                parent_id=state.state_id,
                metadata={
                    "branch_index": idx,
                    "prefix_shared_metadata": prefix_shared,
                },
            )
            for idx in range(count)
        ]

    def execute_rollout(
        self,
        *,
        num_candidates: int,
        horizon: int = 1,
        action_repeat: int = 1,
        chunk_size: int | None = None,
        seed: int = 0,
        storage_dtype: str = "f32",
        obs: Sequence[tuple[str, str, Sequence[int]]] | None = None,
        transfer_policy: Mapping[str, Any] | None = None,
        max_step_calls: int | None = None,
        goal_id: str = "py_goal",
        objective: str = "mean_neg_l1",
        token: Any = None,
    ) -> Any:
        """Executes a full ``encode -> fork -> step -> score`` rollout on ``CallbackEngine``."""
        if self._mode != "native_callback":
            raise NotImplementedError(
                "WorldEngine.execute_rollout requires backend='native' with a callback adapter; "
                f"current mode is {self._mode!r}."
            )
        req: dict[str, Any] = {
            "num_candidates": num_candidates,
            "horizon": horizon,
            "action_repeat": action_repeat,
            "seed": seed,
            "storage_dtype": storage_dtype,
            "obs": [
                (str(name), str(dtype), [int(d) for d in shape])
                for name, dtype, shape in (obs or [("obs", "f32", [1])])
            ],
            "goal_id": goal_id,
            "objective": objective,
        }
        if chunk_size is not None:
            req["chunk_size"] = chunk_size
        if transfer_policy is not None:
            req["transfer_policy"] = dict(transfer_policy)
        if max_step_calls is not None:
            req["max_step_calls"] = max_step_calls
        return self._native_engine.execute(req, token=token)

    def rollout(
        self,
        branches: Sequence[WorldStateRef],
        actions: Sequence[Any],
        *,
        horizon: int = 1,
        chunk_size: int | None = None,
        seed: int = 0,
        storage_dtype: str = "f32",
        transfer_policy: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Rolls out branches under actions (raises in ``schema`` mode)."""
        if self._mode not in ("mock", "native_callback"):
            raise NotImplementedError(
                "WorldEngine.rollout requires an implemented execution backend; "
                f"current mode is {self._mode!r} (no real CUDA backend available, and no silent fallback)."
            )
        if len(branches) == 0:
            raise ValueError("branches must be non-empty")
        if len(actions) != len(branches):
            raise ValueError(
                f"actions length ({len(actions)}) must match branches length ({len(branches)})"
            )
        if self._mode == "native_callback":
            obs_specs = branches[0].metadata.get("obs_specs", [("obs", "f32", [1])])
            res = self.execute_rollout(
                num_candidates=len(branches),
                horizon=horizon,
                chunk_size=chunk_size,
                seed=seed,
                storage_dtype=storage_dtype,
                obs=obs_specs,
                transfer_policy=transfer_policy,
            )
            futures: list[dict[str, Any]] = []
            for idx, branch in enumerate(branches):
                score = res.scores[idx] if idx < len(res.scores) else None
                unc = res.uncertainties[idx] if idx < len(res.uncertainties) else None
                futures.append(
                    {
                        "branch_id": branch.state_id,
                        "branch_index": idx,
                        "score_fp32": float(score) if score is not None else float("nan"),
                        "uncertainty": float(unc) if unc is not None else None,
                        "mode": "native_callback",
                    }
                )
            return {
                "mode": "native_callback",
                "real_gpu_executed": False,
                "num_branches": len(branches),
                "exec_id": res.exec_id,
                "status": res.status,
                "chunk_size": res.chunk_size,
                "completed_candidates": res.completed_candidates,
                "peak_accounted_bytes": res.peak_accounted_bytes,
                "host_copy_bytes": res.host_copy_bytes,
                "host_sync_ops": res.host_sync_ops,
                "step_calls": res.step_calls,
                "zero_leak": res.zero_leak,
                "futures": futures,
            }

        futures = []
        for idx, (branch, action) in enumerate(zip(branches, actions)):
            if callable(self.model):
                val = self.model(branch, action)
                score = float(val) if isinstance(val, (int, float)) else -float(idx)
            elif isinstance(action, Sequence) and not isinstance(action, (str, bytes)):
                score = -math.fsum(float(x) * float(x) for x in action)
            else:
                score = -float(idx)
            futures.append(
                {
                    "branch_id": branch.state_id,
                    "branch_index": idx,
                    "score_fp32": score,
                    "mode": "mock",
                }
            )
        return {
            "mode": "mock",
            "real_gpu_executed": False,
            "num_branches": len(branches),
            "futures": futures,
        }

    def rank(
        self,
        futures: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        *,
        objective: str | Callable[[Mapping[str, Any]], float] = "mean_neg_l1",
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """Ranks rollout futures with deterministic lowest-index tie-breaking."""
        if self._mode not in ("mock", "native_callback"):
            raise NotImplementedError(
                "WorldEngine.rank requires an implemented execution backend; "
                f"current mode is {self._mode!r}."
            )
        items = futures["futures"] if isinstance(futures, Mapping) else futures
        if not items:
            raise ValueError("futures must be non-empty")

        scored: list[tuple[int, str, float]] = []
        for idx, item in enumerate(items):
            if callable(objective):
                val = float(objective(item))
            elif objective in ("mean_neg_l1", "neg_mse_last_step", "weighted_return"):
                val = float(item["score_fp32"])
            else:
                raise ValueError(f"unsupported objective {objective!r}")
            if not math.isfinite(val):
                raise ValueError(f"non-finite score for branch index {idx}: {val!r}")
            scored.append((idx, str(item.get("branch_id", f"branch-{idx}")), val))

        # Deterministic tie-break: higher score wins, lowest index breaks exact ties.
        scored.sort(key=lambda t: (-t[2], t[0]))
        limit = len(scored) if top_k is None else max(0, min(top_k, len(scored)))
        return {
            "mode": self._mode,
            "real_gpu_executed": False,
            "tie_break": "lowest_index",
            "score_dtype": "fp32",
            "ranked": [
                {"candidate_idx": idx, "branch_id": bid, "score_fp32": score}
                for idx, bid, score in scored[:limit]
            ],
        }
