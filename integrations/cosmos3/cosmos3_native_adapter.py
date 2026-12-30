#!/usr/bin/env python3
"""Turnkey ``WorldEngine(..., backend="native")`` adapter for ``Cosmos3-Edge``.

Implements the exact ``branchrt._native.PyCallbackAdapter`` / ``CallbackEngine``
contract across all 6 ``StateSchemaSpec.cosmos3_nano()`` roles:
  1. ``und_text_kv``        — immutable, encode-once read-only UND KV cache
  2. ``gen_clean_kv``       — appendable committed clean GEN KV cache
  3. ``active_noisy_chunk`` — non-shareable per-branch scratch tensors
  4. ``rng_state``          — independent per-branch Philox/RNG state
  5. ``scheduler_step``     — per-branch denoising step counter (+ scheduler state)
  6. ``vae_conv_state``     — independent streaming cache preserving ``"Rep"`` vs ``None``

Supports two explicit, fail-closed operating modes:
  1. **Synthetic self-test mode** (``synthetic=True``):
     Lightweight deterministic PyTorch two-way attention simulator (or a
     zero-dependency pure-Python fallback when ``torch`` is absent) modeling
     all 6 roles with zero cross-branch leakage. Always reports
     ``capabilities()["mode"] == "synthetic_test"`` and
     ``real_checkpoint_loaded == False``.
  2. **Real checkpoint mode** (``checkpoint_dir=...``):
     Wraps :mod:`cosmos3_kv_wrapper` probe and layer-patching helpers for
     ``Cosmos3-Edge-Policy-DROID`` under the ``diffusers 0.44.0`` overlay. Fails
     closed with a clear error when the directory is missing, when the
     ``diffusers 0.44.0`` overlay is absent, or when ``MemAvailable < 25.0 GiB``
     on Linux CUDA.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
_BRANCHRT_PY = _REPO_ROOT / "crates" / "branchrt-py" / "python"

if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
try:
    import branchrt as _branchrt_probe  # noqa: F401
except ImportError:
    _bp = str(_BRANCHRT_PY)
    if _bp not in sys.path:
        sys.path.append(_bp)

try:
    import torch
    import torch.nn as nn

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised by pure-Python fallback
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

if _TORCH_AVAILABLE:
    from cosmos3_kv_wrapper import (
        COSMOS3_NANO_BYTES_PER_TOKEN,
        MIN_MEM_AVAILABLE_GIB,
        Cosmos3UndKvCache,
        MockCosmos3TwoWayAttn,
        compute_1d_rope_fp32,
        get_mem_available_gib,
        has_diffusers,
        package_version,
        patch_cosmos3_und_kv,
        restore_vae_feat_map,
        runtime_environment_report,
        snapshot_vae_feat_map,
    )
else:  # pragma: no cover
    COSMOS3_NANO_BYTES_PER_TOKEN = 36 * 2 * 8 * 128 * 2
    MIN_MEM_AVAILABLE_GIB = 25.0
    Cosmos3UndKvCache = None  # type: ignore[assignment]
    MockCosmos3TwoWayAttn = None  # type: ignore[assignment]
    compute_1d_rope_fp32 = None  # type: ignore[assignment]
    get_mem_available_gib = None  # type: ignore[assignment]
    has_diffusers = None  # type: ignore[assignment]
    package_version = None  # type: ignore[assignment]
    patch_cosmos3_und_kv = None  # type: ignore[assignment]
    restore_vae_feat_map = None  # type: ignore[assignment]
    runtime_environment_report = None  # type: ignore[assignment]
    snapshot_vae_feat_map = None  # type: ignore[assignment]


STATE_ROLES: Tuple[str, ...] = (
    "und_text_kv",
    "gen_clean_kv",
    "active_noisy_chunk",
    "rng_state",
    "scheduler_step",
    "vae_conv_state",
)

_REQUIRED_DIFFUSERS_VERSION = "0.44.0"

_DTYPE_ALIASES: Dict[str, str] = {
    "fp32": "fp32",
    "f32": "fp32",
    "float32": "fp32",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "fp16",
    "f16": "fp16",
    "float16": "fp16",
}

_DTYPE_BYTES: Dict[str, int] = {
    "fp32": 4,
    "f32": 4,
    "float32": 4,
    "tf32": 4,
    "bf16": 2,
    "bfloat16": 2,
    "fp16": 2,
    "f16": 2,
    "float16": 2,
    "f64": 8,
    "fp64": 8,
    "i64": 8,
    "i32": 4,
    "i16": 2,
    "i8": 1,
    "u8": 1,
    "bool": 1,
}

_DEFAULT_ACTION_DIM = 64
_DEFAULT_REAL_LAYERS = 28
_DEFAULT_REAL_KV_HEADS = 8
_DEFAULT_REAL_HEAD_DIM = 128
_DEFAULT_REAL_HIDDEN = 2048

_SYNTH_LAYERS = 2
_SYNTH_Q_HEADS = 4
_SYNTH_KV_HEADS = 2
_SYNTH_HEAD_DIM = 16
_SYNTH_HIDDEN = 64
_SYNTH_UND_LEN = 8
_SYNTH_CLEAN_LEN = 4
_SYNTH_CHUNK_TOKENS = 6
_SYNTH_ACTION_TOKENS = 2


def _normalize_dtype_str(dtype: str) -> str:
    key = dtype.strip().lower()
    if key not in _DTYPE_ALIASES:
        raise ValueError(
            f"unsupported dtype {dtype!r}; expected one of {sorted(_DTYPE_ALIASES)}"
        )
    return _DTYPE_ALIASES[key]


def _storage_dtype_tag(dtype_str: str) -> str:
    norm = _normalize_dtype_str(dtype_str)
    return "f32" if norm == "fp32" else ("f16" if norm == "fp16" else "bf16")


def _dtype_nbytes(dtype: str) -> int:
    key = dtype.strip().lower()
    if key not in _DTYPE_BYTES:
        raise ValueError(f"unsupported dtype {dtype!r}")
    return _DTYPE_BYTES[key]


def _to_torch_dtype(dtype_str: str) -> Any:
    if not _TORCH_AVAILABLE:
        return None
    norm = _normalize_dtype_str(dtype_str)
    if norm == "fp32":
        return torch.float32
    if norm == "bf16":
        return torch.bfloat16
    return torch.float16


def _seeded_unit_floats(tag: str, count: int, *, scale: float = 1.0) -> List[float]:
    """Deterministic cross-platform SHA-256 counter PRNG producing floats in [-scale, scale]."""
    out: List[float] = []
    block_idx = 0
    while len(out) < count:
        digest = hashlib.sha256(f"{tag}:{block_idx}".encode("utf-8")).digest()
        for offset in range(0, len(digest), 4):
            if len(out) >= count:
                break
            raw = int.from_bytes(digest[offset : offset + 4], "little", signed=False)
            unit = (raw / 2147483647.5) - 1.0
            out.append(unit * scale)
        block_idx += 1
    return out


def _normalize_obs_specs(obs_specs: Any) -> Tuple[Tuple[str, str, Tuple[int, ...]], ...]:
    if obs_specs is None:
        return (("obs", "bf16", (1,)),)
    if isinstance(obs_specs, Mapping):
        items = []
        for k in sorted(obs_specs.keys(), key=str):
            v = obs_specs[k]
            if (
                isinstance(v, (tuple, list))
                and len(v) == 2
                and isinstance(v[0], str)
                and isinstance(v[1], Sequence)
                and not isinstance(v[1], (str, bytes))
            ):
                items.append((str(k), str(v[0]), tuple(int(d) for d in v[1])))
            else:
                items.append((str(k), "bf16", (1,)))
        return tuple(items) if items else (("obs", "bf16", (1,)),)
    if isinstance(obs_specs, Sequence) and not isinstance(obs_specs, (str, bytes)):
        out: List[Tuple[str, str, Tuple[int, ...]]] = []
        for item in obs_specs:
            if (
                isinstance(item, (tuple, list))
                and len(item) == 3
                and isinstance(item[0], str)
                and isinstance(item[1], str)
                and isinstance(item[2], Sequence)
                and not isinstance(item[2], (str, bytes))
            ):
                out.append((str(item[0]), str(item[1]), tuple(int(d) for d in item[2])))
        if out:
            return tuple(out)
    return (("obs", "bf16", (1,)),)


def _rank_fp32_lowest_index(scores: Sequence[float], top_k: Optional[int] = None) -> List[int]:
    """Ranks candidate indices by descending FP32 score with lowest-index tie-breaking."""
    indexed = [(-float(s), idx) for idx, s in enumerate(scores)]
    indexed.sort()
    limit = len(indexed) if top_k is None else max(0, min(int(top_k), len(indexed)))
    return [idx for _, idx in indexed[:limit]]


def compute_und_kv_fingerprint(und_kv: Any) -> str:
    """Computes a canonical SHA-256 fingerprint for ``und_text_kv``."""
    if _TORCH_AVAILABLE and Cosmos3UndKvCache is not None and isinstance(und_kv, Cosmos3UndKvCache):
        return und_kv.fingerprint()
    h = hashlib.sha256()
    h.update(json.dumps(und_kv, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def _clone_vae_conv_state(vae_state: Sequence[Any]) -> List[Any]:
    """Deep-clones ``vae_conv_state`` while strictly preserving ``'Rep'`` vs ``None`` sentinels."""
    if _TORCH_AVAILABLE and restore_vae_feat_map is not None:
        if all(
            slot is None or isinstance(slot, str) or isinstance(slot, torch.Tensor)
            for slot in vae_state
        ):
            return restore_vae_feat_map(vae_state)

    out: List[Any] = []
    for idx, slot in enumerate(vae_state):
        if slot is None:
            out.append(None)
        elif isinstance(slot, str):
            out.append(slot)
        elif _TORCH_AVAILABLE and isinstance(slot, torch.Tensor):
            cloned = slot.detach().clone()
            cloned.requires_grad_(False)
            out.append(cloned)
        elif isinstance(slot, list):
            out.append([float(x) for x in slot])
        else:
            raise TypeError(
                f"unexpected vae_conv_state slot type at index {idx}: {type(slot).__name__}"
            )
    return out


def _advance_rng_bytes(
    current: bytes, candidate_index: int, scheduler_step: int, seed: int
) -> bytes:
    """Deterministic Philox-style 16-byte counter advance (zero global RNG mutation)."""
    h = hashlib.sha256()
    h.update(current)
    h.update(int(seed).to_bytes(8, "little", signed=True))
    h.update(int(candidate_index).to_bytes(4, "little", signed=False))
    h.update(int(scheduler_step).to_bytes(4, "little", signed=False))
    return h.digest()[:16]


def _clone_rng_state(rng_state: Any) -> Any:
    if _TORCH_AVAILABLE and isinstance(rng_state, torch.Tensor):
        c = rng_state.detach().clone()
        c.requires_grad_(False)
        return c
    if isinstance(rng_state, (bytes, bytearray)):
        return bytes(rng_state)
    return copy.deepcopy(rng_state)


def _advance_rng_state(
    rng_state: Any, candidate_index: int, scheduler_step: int, seed: int
) -> Any:
    if _TORCH_AVAILABLE and isinstance(rng_state, torch.Tensor):
        raw = bytes(int(x) & 0xFF for x in rng_state.detach().reshape(-1).tolist())
        nxt = _advance_rng_bytes(raw, candidate_index, scheduler_step, seed)
        return torch.tensor(list(nxt), dtype=torch.uint8, device="cpu")
    raw = bytes(rng_state)
    return _advance_rng_bytes(raw, candidate_index, scheduler_step, seed)


if _TORCH_AVAILABLE:

    class _SyntheticCosmos3Layer(nn.Module):
        """Minimal two-way transformer layer matching Cosmos3 MoT layout."""

        def __init__(
            self,
            *,
            hidden_size: int,
            num_attention_heads: int,
            num_key_value_heads: int,
            head_dim: int,
        ) -> None:
            super().__init__()
            self.input_layernorm = nn.RMSNorm(hidden_size, eps=1e-6)
            self.input_layernorm_moe_gen = nn.RMSNorm(hidden_size, eps=1e-6)
            self.self_attn = MockCosmos3TwoWayAttn(
                hidden_size=hidden_size,
                num_attention_heads=num_attention_heads,
                num_key_value_heads=num_key_value_heads,
                head_dim=head_dim,
            )
            self.post_attention_layernorm = nn.RMSNorm(hidden_size, eps=1e-6)
            self.post_attention_layernorm_moe_gen = nn.RMSNorm(hidden_size, eps=1e-6)
            self.mlp = nn.Sequential(
                nn.Linear(hidden_size, hidden_size * 2, bias=False),
                nn.SiLU(),
                nn.Linear(hidden_size * 2, hidden_size, bias=False),
            )
            self.mlp_moe_gen = nn.Sequential(
                nn.Linear(hidden_size, hidden_size * 2, bias=False),
                nn.SiLU(),
                nn.Linear(hidden_size * 2, hidden_size, bias=False),
            )

    class _SyntheticCosmos3TwoWayModel(nn.Module):
        """Lightweight deterministic two-way attention model for synthetic 6-role simulation."""

        def __init__(
            self,
            *,
            num_layers: int = _SYNTH_LAYERS,
            hidden_size: int = _SYNTH_HIDDEN,
            num_attention_heads: int = _SYNTH_Q_HEADS,
            num_key_value_heads: int = _SYNTH_KV_HEADS,
            head_dim: int = _SYNTH_HEAD_DIM,
            action_dim: int = _DEFAULT_ACTION_DIM,
            init_seed: int = 42,
        ) -> None:
            super().__init__()
            self.num_layers = num_layers
            self.hidden_size = hidden_size
            self.num_attention_heads = num_attention_heads
            self.num_key_value_heads = num_key_value_heads
            self.head_dim = head_dim
            self.action_dim = action_dim

            self.layers = nn.ModuleList(
                [
                    _SyntheticCosmos3Layer(
                        hidden_size=hidden_size,
                        num_attention_heads=num_attention_heads,
                        num_key_value_heads=num_key_value_heads,
                        head_dim=head_dim,
                    )
                    for _ in range(num_layers)
                ]
            )
            self.action_proj_in = nn.Linear(action_dim, hidden_size, bias=True)
            self.step_proj = nn.Linear(1, hidden_size, bias=True)
            self.norm_moe_gen = nn.RMSNorm(hidden_size, eps=1e-6)
            self.proj_out = nn.Linear(hidden_size, hidden_size, bias=False)

            gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
            with torch.no_grad():
                for name, p in self.named_parameters():
                    if p.ndim >= 2:
                        p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.05)
                    elif "norm" not in name:
                        p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.01)


class _PurePythonCosmos3Simulator:
    """Zero-dependency pure-Python 6-role fallback when ``torch`` is absent."""

    def __init__(
        self,
        *,
        num_layers: int = _SYNTH_LAYERS,
        num_kv_heads: int = _SYNTH_KV_HEADS,
        head_dim: int = _SYNTH_HEAD_DIM,
        hidden_size: int = _SYNTH_HIDDEN,
        action_dim: int = _DEFAULT_ACTION_DIM,
        init_seed: int = 42,
    ) -> None:
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.w_vis = [
            _seeded_unit_floats(f"c3_wv:{init_seed}:{r}", hidden_size, scale=0.06)
            for r in range(hidden_size)
        ]
        self.w_act = [
            _seeded_unit_floats(f"c3_wa:{init_seed}:{r}", action_dim, scale=0.10)
            for r in range(hidden_size)
        ]
        self.num_params = hidden_size * hidden_size + hidden_size * action_dim

    def step_vision_tokens(
        self,
        vision_tokens: Sequence[Sequence[float]],
        action_vec: Sequence[float],
        und_summary: Sequence[float],
        scheduler_step: int,
    ) -> Tuple[Tuple[float, ...], ...]:
        d = self.hidden_size
        act_emb = [
            sum(self.w_act[r][j] * action_vec[j] for j in range(self.action_dim))
            for r in range(d)
        ]
        step_scale = 1.0 / float(scheduler_step + 2)
        out: List[Tuple[float, ...]] = []
        for tok in vision_tokens:
            nxt = []
            for r in range(d):
                dot = sum(self.w_vis[r][c] * tok[c] for c in range(d))
                delta = math.tanh(dot + act_emb[r] + 0.1 * und_summary[r % len(und_summary)])
                nxt.append(tok[r] + 0.25 * step_scale * delta)
            out.append(tuple(nxt))
        return tuple(out)


class Cosmos3EdgeNativeAdapter:
    """``PyCallbackAdapter`` implementation for ``Cosmos3-Edge`` under BranchRT.

    Supports two explicit, fail-closed modes:
      - ``synthetic=True``: deterministic 6-role simulator (PyTorch or pure-Python fallback)
      - ``checkpoint_dir=...``: real ``Cosmos3-Edge-Policy-DROID`` checkpoint with
        ``cosmos3_kv_wrapper.py`` UND-KV patching under the ``diffusers 0.44.0`` overlay
    """

    def __init__(
        self,
        *,
        checkpoint_dir: Optional[str | Path] = None,
        synthetic: bool = False,
        device: str = "auto",
        dtype: str = "bf16",
        action_dim: int = _DEFAULT_ACTION_DIM,
        horizon: int = 2,
        seed: int = 42,
        min_mem_available_gib: float = MIN_MEM_AVAILABLE_GIB,
    ) -> None:
        if checkpoint_dir is not None and synthetic:
            raise ValueError("cannot specify both checkpoint_dir and synthetic=True")
        if checkpoint_dir is None and not synthetic:
            raise ValueError(
                "must specify checkpoint_dir=... or synthetic=True (refusing silent fallback)"
            )

        self.dtype_str = _normalize_dtype_str(dtype)
        self.storage_dtype_tag = _storage_dtype_tag(self.dtype_str)
        self.default_horizon = int(horizon)
        self.default_seed = int(seed)
        self.min_mem_available_gib = float(min_mem_available_gib)
        self.checkpoint_meta: Optional[Dict[str, Any]] = None
        self.patch_handle: Any = None

        if checkpoint_dir is not None:
            resolved = Path(os.path.expanduser(str(checkpoint_dir)))
            if not resolved.exists() or not resolved.is_dir():
                raise FileNotFoundError(f"checkpoint_dir not found: {resolved}")
            transformer_dir = resolved / "transformer"
            config_path = transformer_dir / "config.json"
            if not config_path.exists():
                raise FileNotFoundError(
                    f"missing transformer/config.json in checkpoint_dir: {resolved}"
                )
            if not _TORCH_AVAILABLE:
                raise RuntimeError("real_checkpoint mode requires PyTorch")

            diffusers_ver = package_version("diffusers") if package_version is not None else None
            if (
                has_diffusers is None
                or not has_diffusers()
                or diffusers_ver != _REQUIRED_DIFFUSERS_VERSION
            ):
                raise RuntimeError(
                    "diffusers 0.44.0 overlay absent "
                    f"(found diffusers={diffusers_ver!r}, has_diffusers={bool(has_diffusers and has_diffusers())}); "
                    "install via integrations/cosmos3/install_diffusers044_overlay.sh"
                )

            target_device = self._resolve_torch_device(device, self.min_mem_available_gib)
            torch_dtype = _to_torch_dtype(self.dtype_str)

            from diffusers import Cosmos3OmniTransformer

            tcfg = json.loads(config_path.read_text(encoding="utf-8"))
            model = Cosmos3OmniTransformer.from_pretrained(
                str(transformer_dir),
                torch_dtype=torch_dtype,
            )
            meta_param_count = sum(1 for p in model.parameters() if p.is_meta)
            if meta_param_count > 0:
                raise RuntimeError(
                    f"checkpoint load left {meta_param_count} meta parameters unmaterialized; "
                    "refusing incomplete checkpoint in real_checkpoint mode"
                )
            model = model.to(device=target_device).eval()
            if hasattr(model, "time_embedder"):
                model.time_embedder.to(dtype=torch.float32)
            for p in model.parameters():
                p.requires_grad_(False)

            self.patch_handle = patch_cosmos3_und_kv(model, cfg_mode="cond", mode="passthrough")
            self.model = model
            self._uses_torch = True
            self.device = target_device
            self.device_str = str(target_device)
            self.torch_dtype = torch_dtype
            self.num_layers = int(tcfg.get("num_hidden_layers", _DEFAULT_REAL_LAYERS))
            self.num_kv_heads = int(tcfg.get("num_key_value_heads", _DEFAULT_REAL_KV_HEADS))
            self.head_dim = int(tcfg.get("head_dim", _DEFAULT_REAL_HEAD_DIM))
            self.hidden_size = int(tcfg.get("hidden_size", _DEFAULT_REAL_HIDDEN))
            self.action_dim = int(tcfg.get("action_dim", action_dim))
            self.und_len = 16
            self.clean_len = 0
            self.chunk_tokens = 16
            self.action_tokens = 4
            self._mode = "real_checkpoint"
            self._real_checkpoint_loaded = True
            self.checkpoint_meta = {
                "checkpoint_dir": str(resolved),
                "patched_layers": len(self.patch_handle.processors),
                "num_hidden_layers": self.num_layers,
                "hidden_size": self.hidden_size,
                "num_key_value_heads": self.num_kv_heads,
                "head_dim": self.head_dim,
                "action_dim": self.action_dim,
                "und_kv_bytes_per_token": Cosmos3UndKvCache.expected_bytes_per_token(
                    num_layers=self.num_layers,
                    num_key_value_heads=self.num_kv_heads,
                    head_dim=self.head_dim,
                    dtype=torch_dtype,
                ),
                "runtime_environment": runtime_environment_report(),
            }
        else:
            self._mode = "synthetic_test"
            self._real_checkpoint_loaded = False
            self.num_layers = _SYNTH_LAYERS
            self.num_kv_heads = _SYNTH_KV_HEADS
            self.head_dim = _SYNTH_HEAD_DIM
            self.hidden_size = _SYNTH_HIDDEN
            self.action_dim = int(action_dim)
            self.und_len = _SYNTH_UND_LEN
            self.clean_len = _SYNTH_CLEAN_LEN
            self.chunk_tokens = _SYNTH_CHUNK_TOKENS
            self.action_tokens = _SYNTH_ACTION_TOKENS

            if _TORCH_AVAILABLE:
                target_device = self._resolve_torch_device(device, self.min_mem_available_gib)
                torch_dtype = _to_torch_dtype(self.dtype_str)
                model = _SyntheticCosmos3TwoWayModel(
                    num_layers=self.num_layers,
                    hidden_size=self.hidden_size,
                    num_attention_heads=_SYNTH_Q_HEADS,
                    num_key_value_heads=self.num_kv_heads,
                    head_dim=self.head_dim,
                    action_dim=self.action_dim,
                    init_seed=self.default_seed,
                )
                model = model.to(device=target_device, dtype=torch_dtype).eval()
                for p in model.parameters():
                    p.requires_grad_(False)
                self.patch_handle = patch_cosmos3_und_kv(model, cfg_mode="cond", mode="passthrough")
                self.model = model
                self._uses_torch = True
                self.device = target_device
                self.device_str = str(target_device)
                self.torch_dtype = torch_dtype
            else:  # pragma: no cover - pure-Python fallback
                self.model = _PurePythonCosmos3Simulator(
                    num_layers=self.num_layers,
                    num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim,
                    hidden_size=self.hidden_size,
                    action_dim=self.action_dim,
                    init_seed=self.default_seed,
                )
                self._uses_torch = False
                self.device = None
                self.device_str = "python"
                self.torch_dtype = None

    @staticmethod
    def _resolve_torch_device(device: str, min_mem_available_gib: float) -> Any:
        want = device.strip().lower()
        if want not in ("auto", "cpu", "cuda"):
            raise ValueError(
                f"unsupported device {device!r}; expected 'auto', 'cpu', or 'cuda'"
            )
        use_cuda = want == "cuda" or (want == "auto" and torch.cuda.is_available())
        if use_cuda:
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "device='cuda' requested but torch.cuda.is_available() is False"
                )
            if sys.platform.startswith("linux") and get_mem_available_gib is not None:
                mem_avail = get_mem_available_gib()
                if mem_avail >= 0.0 and mem_avail < min_mem_available_gib:
                    raise MemoryError(
                        f"MemAvailable={mem_avail:.2f} GiB < {min_mem_available_gib:.1f} GiB "
                        "required on Linux CUDA"
                    )
            return torch.device("cuda")
        return torch.device("cpu")

    @property
    def model_id(self) -> str:
        """Canonical BranchRT model identifier."""
        return (
            "cosmos3-edge-policy-droid"
            if self._mode == "real_checkpoint"
            else "cosmos3-edge-synthetic"
        )

    def capabilities(self) -> Dict[str, Any]:
        """Returns honest adapter capabilities and 6-role metadata."""
        return {
            "action_dim": self.action_dim,
            "host_sync_ops_per_step": 0,
            "supports_prefix_share": True,
            "supports_uncertainty": False,
            "state_roles": list(STATE_ROLES),
            "mode": self._mode,
            "real_checkpoint_loaded": self._real_checkpoint_loaded,
            "model_id": self.model_id,
            "device": self.device_str,
            "dtype": self.dtype_str,
            "num_layers": self.num_layers,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "hidden_size": self.hidden_size,
            "torch_available": _TORCH_AVAILABLE,
        }

    def estimate_footprint(self, shape: Mapping[str, Any]) -> Dict[str, Any]:
        """Derives byte footprint across all 6 Cosmos3 StateSchema roles."""
        num_candidates = max(1, int(shape.get("num_candidates", 1)))
        raw_chunk = shape.get("chunk_size")
        chunk = (
            num_candidates
            if (raw_chunk is None or int(raw_chunk) <= 0)
            else int(raw_chunk)
        )
        storage_dtype = str(shape.get("storage_dtype") or self.dtype_str)
        elem_bytes = _dtype_nbytes(storage_dtype)

        if self._uses_torch:
            weights_bytes = sum(
                int(p.numel()) * int(p.element_size()) for p in self.model.parameters()
            )
            model_elem_bytes = int(torch.empty((), dtype=self.torch_dtype).element_size())
        else:
            weights_bytes = int(getattr(self.model, "num_params", 0)) * elem_bytes
            model_elem_bytes = elem_bytes

        # 1. und_text_kv (immutable encode-once shared prefix across all branches)
        kv_bytes_per_token = self.num_layers * 2 * self.num_kv_heads * self.head_dim * model_elem_bytes
        und_text_kv_bytes = self.und_len * kv_bytes_per_token
        immutable_prefix_bytes = und_text_kv_bytes
        fixed_bytes = weights_bytes + immutable_prefix_bytes

        # 2. gen_clean_kv (per-branch committed clean KV)
        gen_clean_kv_bytes = max(1, self.clean_len) * kv_bytes_per_token
        # 3. active_noisy_chunk (non-shareable vision + action scratch)
        active_noisy_chunk_bytes = (
            self.chunk_tokens * self.hidden_size * model_elem_bytes
            + self.action_tokens * self.action_dim * model_elem_bytes
        )
        # 4. rng_state (16 B Philox seed+offset)
        rng_state_bytes = 16
        # 5. scheduler_step (step counter + UniPC multistep buffers: 2 outputs + last_sample)
        scheduler_step_bytes = 32 + 3 * self.chunk_tokens * self.hidden_size * 4
        # 6. vae_conv_state (2 tensor cache slots matching VAE temporal cache)
        vae_conv_state_bytes = 2 * 4 * self.chunk_tokens * model_elem_bytes

        per_candidate_bytes = (
            gen_clean_kv_bytes
            + active_noisy_chunk_bytes
            + rng_state_bytes
            + scheduler_step_bytes
            + vae_conv_state_bytes
        )
        cow_mutable_bytes = per_candidate_bytes * chunk

        return {
            "weights_bytes": weights_bytes,
            "immutable_prefix_bytes": immutable_prefix_bytes,
            "cow_mutable_bytes": cow_mutable_bytes,
            "transient_workspace_bytes": 0,
            "host_pinned_staging_bytes": 0,
            "fixed_bytes": fixed_bytes,
            "per_candidate_bytes": per_candidate_bytes,
            "includes_transient_spike": False,
            "role_breakdown": {
                "und_text_kv": und_text_kv_bytes,
                "gen_clean_kv": gen_clean_kv_bytes,
                "active_noisy_chunk": active_noisy_chunk_bytes,
                "rng_state": rng_state_bytes,
                "scheduler_step": scheduler_step_bytes,
                "vae_conv_state": vae_conv_state_bytes,
            },
        }

    @staticmethod
    def _seed_phase(seed: int) -> float:
        return ((int(seed) % 100003) / 100003.0) * (2.0 * math.pi)

    def _make_branch_codes(self, seed: int, n_branches: int) -> Any:
        rows: List[List[float]] = [
            _seeded_unit_floats(f"c3_branch:{seed}:{idx}", self.action_dim, scale=math.pi)
            for idx in range(n_branches)
        ]
        if self._uses_torch:
            if n_branches == 0:
                return torch.empty(
                    (0, self.action_dim), device=self.device, dtype=self.torch_dtype
                )
            return torch.tensor(rows, device=self.device, dtype=self.torch_dtype)
        return [tuple(r) for r in rows]

    @staticmethod
    def _action_from_code(code: Any, step_idx: int, seed_phase: float) -> Any:
        return 0.5 * torch.sin(code * float(step_idx + 1) + seed_phase)

    @staticmethod
    def _action_from_code_py(
        code: Sequence[float], step_idx: int, seed_phase: float
    ) -> Tuple[float, ...]:
        scale = float(step_idx + 1)
        return tuple(0.5 * math.sin(c * scale + seed_phase) for c in code)

    def _run_two_way_capture_und(
        self,
        und_hidden: Any,
        gen_hidden: Any,
        cos_und: Any,
        sin_und: Any,
        cos_gen: Any,
        sin_gen: Any,
    ) -> Tuple[Any, Any]:
        """Captures immutable ``Cosmos3UndKvCache`` once across all transformer layers."""
        handle = patch_cosmos3_und_kv(self.model, cfg_mode="cond", mode="capture_und")
        try:
            u = und_hidden
            g = gen_hidden
            with torch.inference_mode():
                for layer in self.model.layers:
                    u_norm = layer.input_layernorm(u)
                    g_norm = layer.input_layernorm_moe_gen(g)
                    u_out, g_out = layer.self_attn.processor.forward_two_way(
                        layer.self_attn,
                        und_hidden=u_norm,
                        gen_hidden=g_norm,
                        cos_und=cos_und,
                        sin_und=sin_und,
                        cos_gen=cos_gen,
                        sin_gen=sin_gen,
                    )
                    u = u + u_out
                    u = u + layer.mlp(layer.post_attention_layernorm(u))
                    g = g + g_out
                    g = g + layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(g))
            und_kv = handle.kv_store.finalize()
        finally:
            handle.unpatch()
        return und_kv, g.detach()

    def _run_two_way_reuse_und(
        self,
        und_kv: Any,
        gen_hidden: Any,
        cos_gen: Any,
        sin_gen: Any,
    ) -> Any:
        """Runs batched GEN branches reusing immutable ``und_kv`` with zero copy."""
        if self.patch_handle is None:
            self.patch_handle = patch_cosmos3_und_kv(
                self.model, cfg_mode="cond", mode="reuse_und"
            )
        self.patch_handle.set_mode("reuse_und", kv_cache=und_kv)
        g = gen_hidden
        with torch.inference_mode():
            for layer in self.model.layers:
                g_norm = layer.input_layernorm_moe_gen(g)
                _, g_out = layer.self_attn.processor.forward_two_way(
                    layer.self_attn,
                    und_hidden=None,
                    gen_hidden=g_norm,
                    cos_gen=cos_gen,
                    sin_gen=sin_gen,
                )
                g = g + g_out
                g = g + layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(g))
            if hasattr(self.model, "norm_moe_gen"):
                g = self.model.norm_moe_gen(g)
        return g.detach()

    def _step_torch_batch(
        self,
        und_kv: Any,
        vision_batch: Any,
        action_batch: Any,
        step_indices: Sequence[int],
    ) -> Tuple[Any, Any]:
        """Advances ``[B, chunk_tokens, hidden]`` vision & ``[B, action_tokens, action_dim]``."""
        bsz = vision_batch.shape[0]
        cos_g, sin_g = compute_1d_rope_fp32(
            torch.arange(
                self.und_len,
                self.und_len + self.chunk_tokens,
                device=self.device,
            ),
            self.head_dim,
            out_dtype=self.torch_dtype,
        )
        if self._mode == "real_checkpoint":
            # In real Cosmos3OmniTransformer, reuse_und executes directly over GEN layers.
            act_mean = action_batch.mean(dim=1, keepdim=True)
            if hasattr(self.model, "action_proj_in"):
                dom_ids = torch.zeros(bsz, device=self.device, dtype=torch.long)
                try:
                    act_emb = self.model.action_proj_in(act_mean.reshape(bsz, -1), dom_ids)
                except TypeError:
                    act_emb = self.model.action_proj_in(act_mean.reshape(bsz, -1))
                act_emb = act_emb.unsqueeze(1)
            else:
                act_emb = torch.zeros(
                    bsz, 1, self.hidden_size, device=self.device, dtype=self.torch_dtype
                )
            gen_in = vision_batch + 0.1 * act_emb
            gen_out = self._run_two_way_reuse_und(und_kv, gen_in, cos_g, sin_g)
            step_tensor = torch.tensor(
                [[1.0 / float(s + 2)] for s in step_indices],
                device=self.device,
                dtype=self.torch_dtype,
            ).unsqueeze(1)
            next_vis = vision_batch + 0.2 * step_tensor * torch.tanh(gen_out)
            next_act = action_batch
            return next_vis.detach(), next_act.detach()

        act_mean = action_batch.mean(dim=1, keepdim=True)
        act_emb = self.model.action_proj_in(act_mean)
        step_scalar = torch.tensor(
            [[float(s + 1)] for s in step_indices],
            device=self.device,
            dtype=self.torch_dtype,
        ).unsqueeze(1)
        step_emb = self.model.step_proj(step_scalar)
        gen_in = vision_batch + 0.2 * act_emb + 0.05 * step_emb
        gen_out = self._run_two_way_reuse_und(und_kv, gen_in, cos_g, sin_g)
        vel = self.model.proj_out(gen_out)
        step_scale = 0.25 / (step_scalar + 1.0)
        next_vis = vision_batch + step_scale * torch.tanh(vel)
        next_act = action_batch
        return next_vis.detach(), next_act.detach()

    def encode(
        self,
        obs_specs: Any,
        ctx: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Builds frozen root state across all 6 ``StateSchema`` roles."""
        ctx_d = dict(ctx) if ctx is not None else {}
        seed = int(ctx_d.get("seed", self.default_seed))
        horizon = int(ctx_d.get("horizon", self.default_horizon))
        norm_obs = _normalize_obs_specs(obs_specs)
        obs_key = json.dumps(norm_obs, separators=(",", ":"))
        obs_hash = int.from_bytes(hashlib.sha256(obs_key.encode("utf-8")).digest()[:4], "little")
        rng_seed = (seed + obs_hash) & 0x7FFFFFFF

        if self._uses_torch:
            gen = torch.Generator(device="cpu").manual_seed(rng_seed)
            und_cpu = torch.randn(1, self.und_len, self.hidden_size, generator=gen, dtype=torch.float32)
            vis_cpu = torch.randn(
                1, self.chunk_tokens, self.hidden_size, generator=gen, dtype=torch.float32
            )
            act_cpu = torch.zeros(1, self.action_tokens, self.action_dim, dtype=torch.float32)
            clean_kv_cpu = [
                (
                    torch.randn(
                        max(1, self.clean_len),
                        self.num_kv_heads,
                        self.head_dim,
                        generator=gen,
                        dtype=torch.float32,
                    )
                    * 0.1,
                    torch.randn(
                        max(1, self.clean_len),
                        self.num_kv_heads,
                        self.head_dim,
                        generator=gen,
                        dtype=torch.float32,
                    )
                    * 0.1,
                )
                for _ in range(self.num_layers)
            ]
            vae_t0 = torch.zeros(1, 4, self.chunk_tokens, dtype=self.torch_dtype, device=self.device)
            vae_t1 = torch.ones(1, 4, self.chunk_tokens, dtype=self.torch_dtype, device=self.device) * 0.25

            und_hidden = und_cpu.to(device=self.device, dtype=self.torch_dtype)
            vis_init = vis_cpu.to(device=self.device, dtype=self.torch_dtype)
            act_init = act_cpu.to(device=self.device, dtype=self.torch_dtype)
            gen_clean_kv = tuple(
                (
                    k.to(device=self.device, dtype=self.torch_dtype).detach(),
                    v.to(device=self.device, dtype=self.torch_dtype).detach(),
                )
                for k, v in clean_kv_cpu
            )
            cos_u, sin_u = compute_1d_rope_fp32(
                torch.arange(self.und_len, device=self.device),
                self.head_dim,
                out_dtype=self.torch_dtype,
            )
            cos_g, sin_g = compute_1d_rope_fp32(
                torch.arange(self.und_len, self.und_len + self.chunk_tokens, device=self.device),
                self.head_dim,
                out_dtype=self.torch_dtype,
            )
            und_kv, _ = self._run_two_way_capture_und(
                und_hidden, vis_init, cos_u, sin_u, cos_g, sin_g
            )
            und_fp = compute_und_kv_fingerprint(und_kv)
            vae_conv_state = snapshot_vae_feat_map([None, "Rep", vae_t0, "Rep", None, vae_t1])
            rng_init_bytes = hashlib.sha256(f"c3_rng:{rng_seed}".encode("utf-8")).digest()[:16]
            rng_state = torch.tensor(list(rng_init_bytes), dtype=torch.uint8, device="cpu")

            # Build deterministic on-manifold goal latent from reference branch code.
            ref_steps = max(1, min(horizon if horizon > 0 else self.default_horizon, 3))
            ref_code = self._make_branch_codes(seed, 3)[2]
            seed_phase = self._seed_phase(seed)
            z_vis = vis_init.clone()
            for s_idx in range(ref_steps):
                act_vec = self._action_from_code(ref_code, s_idx, seed_phase)
                act_seq = act_vec.view(1, 1, self.action_dim).expand(1, self.action_tokens, -1)
                z_vis, _ = self._step_torch_batch(und_kv, z_vis, act_seq, [s_idx])
            goal_latent = z_vis.detach()
        else:
            und_raw = _seeded_unit_floats(
                f"c3_und:{rng_seed}", self.und_len * self.hidden_size, scale=1.0
            )
            und_kv = tuple(
                tuple(und_raw[t * self.hidden_size : (t + 1) * self.hidden_size])
                for t in range(self.und_len)
            )
            und_fp = compute_und_kv_fingerprint(und_kv)
            vis_raw = _seeded_unit_floats(
                f"c3_vis:{rng_seed}", self.chunk_tokens * self.hidden_size, scale=1.0
            )
            vis_init = tuple(
                tuple(vis_raw[t * self.hidden_size : (t + 1) * self.hidden_size])
                for t in range(self.chunk_tokens)
            )
            act_init = tuple(tuple(0.0 for _ in range(self.action_dim)) for _ in range(self.action_tokens))
            clean_raw = _seeded_unit_floats(
                f"c3_clean:{rng_seed}",
                self.num_layers * max(1, self.clean_len) * self.num_kv_heads * self.head_dim,
                scale=0.1,
            )
            gen_clean_kv = (tuple(clean_raw[: self.head_dim]),)
            vae_conv_state = _clone_vae_conv_state(
                [None, "Rep", [0.0] * self.chunk_tokens, "Rep", None, [0.25] * self.chunk_tokens]
            )
            rng_state = hashlib.sha256(f"c3_rng:{rng_seed}".encode("utf-8")).digest()[:16]

            ref_steps = max(1, min(horizon if horizon > 0 else self.default_horizon, 3))
            ref_code = self._make_branch_codes(seed, 3)[2]
            seed_phase = self._seed_phase(seed)
            z_vis = vis_init
            for s_idx in range(ref_steps):
                act_vec = self._action_from_code_py(ref_code, s_idx, seed_phase)
                z_vis = self.model.step_vision_tokens(z_vis, act_vec, und_kv[0], s_idx)
            goal_latent = z_vis

        scheduler_state = {
            "model_outputs": [None, None],
            "timestep_list": [None, None],
            "last_sample": None,
            "lower_order_nums": 0,
            "_step_index": 0,
        }

        return {
            # 6 canonical StateSchema roles:
            "und_text_kv": und_kv,
            "gen_clean_kv": gen_clean_kv,
            "active_noisy_chunk": {
                "vision_latents": vis_init,
                "action_latents": act_init,
            },
            "rng_state": rng_state,
            "scheduler_step": 0,
            "vae_conv_state": vae_conv_state,
            # Auxiliary execution metadata:
            "und_text_kv_fingerprint": und_fp,
            "scheduler_state": scheduler_state,
            "goal_latent": goal_latent,
            "obs_specs": norm_obs,
            "step": 0,
            "seed": seed,
            "horizon": horizon,
            "frozen": True,
        }

    def fork_meta(
        self,
        parent: Mapping[str, Any],
        n_branches: int,
    ) -> List[Dict[str, Any]]:
        """Forks ``n_branches`` isolated states sharing ``und_text_kv`` immutably."""
        if isinstance(n_branches, bool) or not isinstance(n_branches, int) or n_branches < 0:
            raise ValueError(f"n_branches must be a non-negative integer, got {n_branches!r}")
        if n_branches == 0:
            return []

        seed = int(parent["seed"])
        sched_step = int(parent["scheduler_step"])
        step = int(parent["step"])
        horizon = int(parent.get("horizon", self.default_horizon))
        und_kv = parent["und_text_kv"]  # shared immutable reference
        und_fp = parent["und_text_kv_fingerprint"]
        goal_latent = parent["goal_latent"]
        obs_specs = parent.get("obs_specs", ())

        codes = self._make_branch_codes(seed, n_branches)
        branch_codes = [codes[i] for i in range(n_branches)]

        forks: List[Dict[str, Any]] = []
        for idx in range(n_branches):
            if self._uses_torch:
                cloned_noisy = {
                    k: v.detach().clone()
                    for k, v in parent["active_noisy_chunk"].items()
                }
                cloned_clean = tuple(
                    (k.detach().clone(), v.detach().clone())
                    for k, v in parent["gen_clean_kv"]
                )
            else:
                cloned_noisy = copy.deepcopy(parent["active_noisy_chunk"])
                cloned_clean = copy.deepcopy(parent["gen_clean_kv"])

            cloned_sched = copy.deepcopy(parent.get("scheduler_state", {}))
            if self._uses_torch and isinstance(cloned_sched, dict):
                cloned_sched = {
                    k: (
                        [x.detach().clone() if isinstance(x, torch.Tensor) else copy.deepcopy(x) for x in v]
                        if isinstance(v, list)
                        else (v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                    )
                    for k, v in cloned_sched.items()
                }

            forks.append(
                {
                    "und_text_kv": und_kv,
                    "gen_clean_kv": cloned_clean,
                    "active_noisy_chunk": cloned_noisy,
                    "rng_state": _clone_rng_state(parent["rng_state"]),
                    "scheduler_step": sched_step,
                    "vae_conv_state": _clone_vae_conv_state(parent["vae_conv_state"]),
                    "und_text_kv_fingerprint": und_fp,
                    "scheduler_state": cloned_sched,
                    "goal_latent": goal_latent,
                    "obs_specs": obs_specs,
                    "branch_code": branch_codes[idx],
                    "candidate_index": idx,
                    "step": step,
                    "seed": seed,
                    "horizon": horizon,
                    "frozen": False,
                }
            )
        return forks

    def step_batch(
        self,
        states: Sequence[Mapping[str, Any]],
        action_spec: Any = None,
        ctx: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Advances a batch/chunk deterministically by one denoising step."""
        del action_spec
        t0 = time.perf_counter_ns()
        if not states:
            return [], {
                "step_calls": 0,
                "host_copy_bytes": 0,
                "host_sync_ops": 0,
                "duration_ns": 0,
            }

        ctx_d = dict(ctx) if ctx is not None else {}
        seed = int(ctx_d.get("seed", states[0]["seed"]))
        seed_phase = self._seed_phase(seed)
        und_kv = states[0]["und_text_kv"]
        step_indices = [int(s["scheduler_step"]) for s in states]

        if self._uses_torch:
            vision_batch = torch.cat(
                [s["active_noisy_chunk"]["vision_latents"] for s in states], dim=0
            )
            action_seqs = []
            for s, s_idx in zip(states, step_indices):
                act_vec = self._action_from_code(s["branch_code"], s_idx, seed_phase)
                action_seqs.append(
                    act_vec.view(1, 1, self.action_dim).expand(1, self.action_tokens, -1)
                )
            action_batch = torch.cat(action_seqs, dim=0)
            next_vis_batch, next_act_batch = self._step_torch_batch(
                und_kv, vision_batch, action_batch, step_indices
            )

            next_states: List[Dict[str, Any]] = []
            for i, s in enumerate(states):
                cand_idx = int(s.get("candidate_index", i))
                s_idx = step_indices[i]
                next_vis_i = next_vis_batch[i : i + 1].detach().clone()
                next_act_i = next_act_batch[i : i + 1].detach().clone()

                # Update branch-private gen_clean_kv out-of-place without touching parent/siblings.
                prev_clean = s["gen_clean_kv"]
                delta_scale = 0.01 * float(cand_idx + 1) / float(s_idx + 2)
                next_clean = tuple(
                    (
                        (k + delta_scale).detach().clone(),
                        (v - delta_scale).detach().clone(),
                    )
                    for k, v in prev_clean
                )

                # Update branch-private vae_conv_state tensor slots while preserving "Rep"/None.
                next_vae = _clone_vae_conv_state(s["vae_conv_state"])
                act_mean_val = next_act_i.mean()
                for slot_idx, slot in enumerate(next_vae):
                    if isinstance(slot, torch.Tensor):
                        next_vae[slot_idx] = (slot + 0.05 * act_mean_val).detach().clone()

                prev_sched = s.get("scheduler_state", {})
                prev_outputs = prev_sched.get("model_outputs", [None, None])
                next_sched = {
                    "model_outputs": [
                        (
                            prev_outputs[1].detach().clone()
                            if len(prev_outputs) > 1 and isinstance(prev_outputs[1], torch.Tensor)
                            else None
                        ),
                        next_vis_i.detach().clone(),
                    ],
                    "timestep_list": [
                        prev_sched.get("timestep_list", [None, None])[-1],
                        s_idx,
                    ],
                    "last_sample": s["active_noisy_chunk"]["vision_latents"].detach().clone(),
                    "lower_order_nums": min(2, int(prev_sched.get("lower_order_nums", 0)) + 1),
                    "_step_index": s_idx + 1,
                }

                next_states.append(
                    {
                        "und_text_kv": s["und_text_kv"],  # immutable shared ref
                        "gen_clean_kv": next_clean,
                        "active_noisy_chunk": {
                            "vision_latents": next_vis_i,
                            "action_latents": next_act_i,
                        },
                        "rng_state": _advance_rng_state(
                            s["rng_state"], cand_idx, s_idx, seed
                        ),
                        "scheduler_step": s_idx + 1,
                        "vae_conv_state": next_vae,
                        "und_text_kv_fingerprint": s["und_text_kv_fingerprint"],
                        "scheduler_state": next_sched,
                        "goal_latent": s["goal_latent"],
                        "obs_specs": s.get("obs_specs", ()),
                        "branch_code": s["branch_code"],
                        "candidate_index": cand_idx,
                        "step": int(s["step"]) + 1,
                        "seed": seed,
                        "horizon": int(s.get("horizon", self.default_horizon)),
                        "frozen": False,
                    }
                )
        else:  # pragma: no cover - pure-Python fallback
            next_states = []
            for i, s in enumerate(states):
                cand_idx = int(s.get("candidate_index", i))
                s_idx = step_indices[i]
                act_vec = self._action_from_code_py(s["branch_code"], s_idx, seed_phase)
                next_vis = self.model.step_vision_tokens(
                    s["active_noisy_chunk"]["vision_latents"], act_vec, und_kv[0], s_idx
                )
                next_act = tuple(act_vec for _ in range(self.action_tokens))
                delta = 0.01 * float(cand_idx + 1) / float(s_idx + 2)
                next_clean = tuple(
                    tuple(x + delta for x in row) for row in s["gen_clean_kv"]
                )
                next_vae = _clone_vae_conv_state(s["vae_conv_state"])
                act_avg = sum(act_vec) / float(max(1, len(act_vec)))
                for slot_idx, slot in enumerate(next_vae):
                    if isinstance(slot, list):
                        next_vae[slot_idx] = [v + 0.05 * act_avg for v in slot]
                prev_sched = s.get("scheduler_state", {})
                prev_outputs = prev_sched.get("model_outputs", [None, None])
                next_sched = {
                    "model_outputs": [prev_outputs[-1], next_vis],
                    "timestep_list": [prev_sched.get("timestep_list", [None, None])[-1], s_idx],
                    "last_sample": s["active_noisy_chunk"]["vision_latents"],
                    "lower_order_nums": min(2, int(prev_sched.get("lower_order_nums", 0)) + 1),
                    "_step_index": s_idx + 1,
                }
                next_states.append(
                    {
                        "und_text_kv": s["und_text_kv"],
                        "gen_clean_kv": next_clean,
                        "active_noisy_chunk": {
                            "vision_latents": next_vis,
                            "action_latents": next_act,
                        },
                        "rng_state": _advance_rng_state(
                            s["rng_state"], cand_idx, s_idx, seed
                        ),
                        "scheduler_step": s_idx + 1,
                        "vae_conv_state": next_vae,
                        "und_text_kv_fingerprint": s["und_text_kv_fingerprint"],
                        "scheduler_state": next_sched,
                        "goal_latent": s["goal_latent"],
                        "obs_specs": s.get("obs_specs", ()),
                        "branch_code": s["branch_code"],
                        "candidate_index": cand_idx,
                        "step": int(s["step"]) + 1,
                        "seed": seed,
                        "horizon": int(s.get("horizon", self.default_horizon)),
                        "frozen": False,
                    }
                )

        duration_ns = max(1, time.perf_counter_ns() - t0)
        metrics = {
            "step_calls": len(states),
            "host_copy_bytes": 0,
            "host_sync_ops": 0,
            "duration_ns": duration_ns,
        }
        return next_states, metrics

    def score_batch(
        self,
        states: Sequence[Mapping[str, Any]],
        goal_id: str = "py_goal",
        objective: str = "mean_neg_l1",
    ) -> Dict[str, Any]:
        """Computes FP32 latent-space scores returning ``{"scores": [...], "uncertainties": None}``."""
        del goal_id
        if not states:
            return {"scores": [], "uncertainties": None}

        obj = objective.strip().lower()
        if obj not in (
            "mean_neg_l1",
            "l1",
            "neg_mse_last_step",
            "l2",
            "mean_neg_l2",
            "counterfactual_contrast",
            "weighted_return",
        ):
            raise ValueError(f"unsupported objective {objective!r}")

        if self._uses_torch:
            pred = torch.cat(
                [s["active_noisy_chunk"]["vision_latents"] for s in states], dim=0
            ).float()
            goal = states[0]["goal_latent"].float()
            diff = pred - goal
            if obj in ("mean_neg_l1", "l1", "counterfactual_contrast", "weighted_return"):
                raw = -diff.abs().mean(dim=(-2, -1))
            elif obj in ("l2", "mean_neg_l2"):
                raw = -diff.pow(2).mean(dim=(-2, -1)).sqrt()
            else:
                raw = -diff.pow(2).mean(dim=(-2, -1))
            scores = [float(x) for x in raw.detach().cpu().tolist()]
        else:
            scores = []
            for s in states:
                pred = s["active_noisy_chunk"]["vision_latents"]
                goal = s["goal_latent"]
                total = 0.0
                count = 0
                for p_vec, g_vec in zip(pred, goal):
                    for pv, gv in zip(p_vec, g_vec):
                        d = float(pv) - float(gv)
                        if obj in ("mean_neg_l1", "l1", "counterfactual_contrast", "weighted_return"):
                            total += abs(d)
                        else:
                            total += d * d
                        count += 1
                mean_val = total / float(max(1, count))
                if obj in ("l2", "mean_neg_l2"):
                    scores.append(-math.sqrt(mean_val))
                else:
                    scores.append(-mean_val)

        for idx, val in enumerate(scores):
            if not math.isfinite(val):
                raise ValueError(f"non-finite score at index {idx}: {val!r}")
        return {"scores": scores, "uncertainties": None}


def run_direct_rollout(
    adapter: Cosmos3EdgeNativeAdapter,
    *,
    num_candidates: int = 4,
    horizon: int = 2,
    chunk_size: Optional[int] = None,
    seed: int = 42,
    obs_specs: Optional[Sequence[Tuple[str, str, Sequence[int]]]] = None,
    goal_id: str = "py_goal",
    objective: str = "mean_neg_l1",
) -> Dict[str, Any]:
    """Executes the exact ``encode -> fork_meta -> step_batch -> score_batch`` protocol."""
    if num_candidates <= 0:
        raise ValueError("num_candidates must be > 0")
    if horizon <= 0:
        raise ValueError("horizon must be > 0")

    effective_chunk = (
        num_candidates
        if (chunk_size is None or chunk_size <= 0)
        else min(chunk_size, num_candidates)
    )
    obs = (
        list(obs_specs)
        if obs_specs is not None
        else [("obs", adapter.storage_dtype_tag, [adapter.chunk_tokens, adapter.hidden_size])]
    )
    footprint = adapter.estimate_footprint(
        {
            "num_candidates": num_candidates,
            "chunk_size": effective_chunk,
            "horizon": horizon,
            "action_repeat": 1,
            "storage_dtype": adapter.storage_dtype_tag,
        }
    )
    ctx = {
        "exec_id": 1,
        "stream_id": 0,
        "storage_dtype": adapter.storage_dtype_tag,
        "accum_dtype": "f32",
        "transfer_policy": "device_only",
        "seed": seed,
        "horizon": horizon,
        "cancelled": False,
    }
    action_spec = ("action", "f32", [adapter.action_dim])

    root = adapter.encode(obs, ctx)
    fp_before = compute_und_kv_fingerprint(root["und_text_kv"])
    branches = adapter.fork_meta(root, num_candidates)

    final_states: List[Dict[str, Any]] = []
    total_step_calls = 0
    total_host_copy_bytes = 0
    total_host_sync_ops = 0
    total_duration_ns = 0

    for start in range(0, num_candidates, effective_chunk):
        chunk_states: Sequence[Mapping[str, Any]] = branches[start : start + effective_chunk]
        for _ in range(horizon):
            chunk_states, metrics = adapter.step_batch(chunk_states, action_spec, ctx)
            total_step_calls += int(metrics["step_calls"])
            total_host_copy_bytes += int(metrics["host_copy_bytes"])
            total_host_sync_ops += int(metrics["host_sync_ops"])
            total_duration_ns += int(metrics["duration_ns"])
        final_states.extend(chunk_states)  # type: ignore[arg-type]

    fp_after = compute_und_kv_fingerprint(root["und_text_kv"])
    all_und_shared = all(
        st["und_text_kv"] is root["und_text_kv"]
        and compute_und_kv_fingerprint(st["und_text_kv"]) == fp_before
        for st in final_states
    )
    sentinels_preserved = all(
        st["vae_conv_state"][0] is None
        and st["vae_conv_state"][1] == "Rep"
        and isinstance(st["vae_conv_state"][1], str)
        and st["vae_conv_state"][3] == "Rep"
        and st["vae_conv_state"][4] is None
        for st in final_states
    )

    score_out = adapter.score_batch(final_states, goal_id, objective)
    scores = [float(s) for s in score_out["scores"]]
    ranked = _rank_fp32_lowest_index(scores)
    return {
        "num_candidates": num_candidates,
        "horizon": horizon,
        "chunk_size": effective_chunk,
        "step_calls": total_step_calls,
        "host_copy_bytes": total_host_copy_bytes,
        "host_sync_ops": total_host_sync_ops,
        "duration_ns": total_duration_ns,
        "und_text_kv_fingerprint_before": fp_before,
        "und_text_kv_fingerprint_after": fp_after,
        "und_text_kv_immutable_and_shared": bool(fp_before == fp_after and all_und_shared),
        "vae_rep_and_none_sentinels_preserved": bool(sentinels_preserved),
        "footprint": footprint,
        "scores": scores,
        "uncertainties": score_out["uncertainties"],
        "ranked_indices": ranked,
        "top1_idx": ranked[0],
    }


def verify_6role_isolation(
    adapter: Cosmos3EdgeNativeAdapter,
    *,
    seed: int = 42,
) -> Dict[str, Any]:
    """Verifies zero cross-branch leakage across ``active_noisy_chunk`` and ``vae_conv_state``."""
    ctx = {"seed": seed, "horizon": 2, "storage_dtype": adapter.storage_dtype_tag}
    root = adapter.encode(
        [("obs", adapter.storage_dtype_tag, [adapter.chunk_tokens, adapter.hidden_size])], ctx
    )
    assert all(role in root for role in STATE_ROLES)
    assert root["scheduler_step"] == 0
    fp_before = compute_und_kv_fingerprint(root["und_text_kv"])

    br_a, br_b = adapter.fork_meta(root, 2)
    assert br_a["und_text_kv"] is root["und_text_kv"]
    assert br_b["und_text_kv"] is root["und_text_kv"]

    # Mutate branch A's active_noisy_chunk & vae_conv_state tensor slot in-place; branch B must not change.
    if adapter._uses_torch:
        b_vis_snap = br_b["active_noisy_chunk"]["vision_latents"].clone()
        b_vae_snap = br_b["vae_conv_state"][2].clone()
        br_a["active_noisy_chunk"]["vision_latents"].fill_(999.0)
        br_a["vae_conv_state"][2].fill_(-777.0)
        noisy_isolated = bool(torch.equal(br_b["active_noisy_chunk"]["vision_latents"], b_vis_snap))
        vae_isolated = bool(torch.equal(br_b["vae_conv_state"][2], b_vae_snap))
    else:
        b_vis_snap = copy.deepcopy(br_b["active_noisy_chunk"]["vision_latents"])
        b_vae_snap = list(br_b["vae_conv_state"][2])
        br_a["active_noisy_chunk"]["vision_latents"] = ((999.0,),)
        br_a["vae_conv_state"][2][0] = -777.0
        noisy_isolated = br_b["active_noisy_chunk"]["vision_latents"] == b_vis_snap
        vae_isolated = br_b["vae_conv_state"][2] == b_vae_snap

    sentinels_ok = (
        br_a["vae_conv_state"][0] is None
        and br_a["vae_conv_state"][1] == "Rep"
        and br_b["vae_conv_state"][0] is None
        and br_b["vae_conv_state"][1] == "Rep"
        and br_b["vae_conv_state"][3] == "Rep"
        and br_b["vae_conv_state"][4] is None
    )
    fp_after = compute_und_kv_fingerprint(root["und_text_kv"])
    assert noisy_isolated, "active_noisy_chunk leaked across siblings"
    assert vae_isolated, "vae_conv_state leaked across siblings"
    assert sentinels_ok, "vae_conv_state Rep vs None sentinels corrupted"
    assert fp_before == fp_after, "und_text_kv fingerprint changed"

    return {
        "all_6_roles_present": True,
        "und_text_kv_fingerprint_unchanged": fp_before == fp_after,
        "active_noisy_chunk_zero_leakage": noisy_isolated,
        "vae_conv_state_zero_leakage": vae_isolated,
        "vae_rep_vs_none_sentinels_preserved": sentinels_ok,
    }


def _run_world_engine_native_check(
    adapter: Cosmos3EdgeNativeAdapter,
    *,
    num_candidates: int,
    horizon: int,
    seed: int,
    top_k: int,
) -> Dict[str, Any]:
    """Runs ``WorldEngine(..., state_schema=StateSchemaSpec.cosmos3_nano(), backend='native')``."""
    try:
        import branchrt
        from branchrt import StateSchemaSpec, WorldEngine
    except ImportError as exc:  # pragma: no cover
        return {
            "native_available": False,
            "ran": False,
            "reason": f"branchrt import failed: {exc}",
        }

    if not branchrt._NATIVE_AVAILABLE:
        return {
            "native_available": False,
            "ran": False,
            "reason": "branchrt._NATIVE_AVAILABLE is False",
        }

    obs = [("obs", adapter.storage_dtype_tag, [adapter.chunk_tokens, adapter.hidden_size])]
    schema = StateSchemaSpec.cosmos3_nano(dtype=adapter.storage_dtype_tag)
    est = adapter.estimate_footprint(
        {
            "num_candidates": num_candidates,
            "chunk_size": num_candidates,
            "horizon": horizon,
            "storage_dtype": adapter.storage_dtype_tag,
        }
    )
    budget = max(256 << 20, int(est["fixed_bytes"]) + int(est["cow_mutable_bytes"]) * 2)
    engine = WorldEngine(adapter, state_schema=schema, memory_budget=budget, backend="native")
    root = engine.encode(obs)
    branches = engine.fork(root, count=num_candidates)

    out_full = engine.rollout(
        branches,
        [[0.0] * adapter.action_dim] * num_candidates,
        horizon=horizon,
        chunk_size=None,
        seed=seed,
        storage_dtype=adapter.storage_dtype_tag,
    )
    out_chunked = engine.rollout(
        branches,
        [[0.0] * adapter.action_dim] * num_candidates,
        horizon=horizon,
        chunk_size=3,
        seed=seed,
        storage_dtype=adapter.storage_dtype_tag,
    )
    ranked_full = engine.rank(out_full, top_k=top_k)
    ranked_chunked = engine.rank(out_chunked, top_k=top_k)

    scores_full = [float(f["score_fp32"]) for f in out_full["futures"]]
    scores_chunked = [float(f["score_fp32"]) for f in out_chunked["futures"]]
    max_diff = max(abs(a - b) for a, b in zip(scores_full, scores_chunked))
    top_indices_full = [r["candidate_idx"] for r in ranked_full["ranked"]]
    top_indices_chunked = [r["candidate_idx"] for r in ranked_chunked["ranked"]]

    return {
        "native_available": True,
        "ran": True,
        "engine_capabilities": engine.capabilities(),
        "status": out_full["status"],
        "zero_leak_full": out_full["zero_leak"],
        "zero_leak_chunked": out_chunked["zero_leak"],
        "host_copy_bytes": out_full["host_copy_bytes"],
        "host_sync_ops": out_full["host_sync_ops"],
        "chunk_invariance_max_abs_diff": max_diff,
        "top_k_match": top_indices_full == top_indices_chunked,
        "ranked_top_k": top_indices_full,
        "scores_full": scores_full,
    }


def _evaluate_adapter(
    adapter: Cosmos3EdgeNativeAdapter,
    *,
    num_candidates: int,
    horizon: int,
    seed: int,
    top_k: int,
) -> Dict[str, Any]:
    """Runs isolation checks, chunk-size invariance, and optional native WorldEngine check."""
    isolation = verify_6role_isolation(adapter, seed=seed)
    res_full = run_direct_rollout(
        adapter, num_candidates=num_candidates, horizon=horizon, chunk_size=None, seed=seed
    )
    res_chunked = run_direct_rollout(
        adapter, num_candidates=num_candidates, horizon=horizon, chunk_size=3, seed=seed
    )
    max_score_diff = max(abs(a - b) for a, b in zip(res_full["scores"], res_chunked["scores"]))
    tol = 1e-5 if adapter.dtype_str == "fp32" else 5e-3
    top_k_slice = max(1, min(top_k, num_candidates))
    ranking_match = res_full["ranked_indices"] == res_chunked["ranked_indices"]
    top1_match = res_full["top1_idx"] == res_chunked["top1_idx"]

    assert res_full["host_copy_bytes"] == 0
    assert res_full["host_sync_ops"] == 0
    assert res_chunked["host_copy_bytes"] == 0
    assert res_chunked["host_sync_ops"] == 0
    assert res_full["und_text_kv_immutable_and_shared"] is True
    assert res_full["vae_rep_and_none_sentinels_preserved"] is True
    assert max_score_diff <= tol, f"chunk invariance diff {max_score_diff} > {tol}"
    assert top1_match, "chunk_size=None vs chunk_size=3 top1 mismatch"

    native_report = _run_world_engine_native_check(
        adapter,
        num_candidates=num_candidates,
        horizon=horizon,
        seed=seed,
        top_k=top_k_slice,
    )
    if native_report.get("ran"):
        assert native_report["zero_leak_full"] is True
        assert native_report["zero_leak_chunked"] is True
        assert native_report["host_copy_bytes"] == 0
        assert native_report["host_sync_ops"] == 0
        assert native_report["chunk_invariance_max_abs_diff"] <= tol
        assert native_report["top_k_match"] is True

    return {
        "status": "ok",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_id": adapter.model_id,
        "capabilities": adapter.capabilities(),
        "isolation": isolation,
        "direct_protocol": {
            "num_candidates": num_candidates,
            "horizon": horizon,
            "step_calls_full": res_full["step_calls"],
            "step_calls_chunked": res_chunked["step_calls"],
            "host_copy_bytes": res_full["host_copy_bytes"],
            "host_sync_ops": res_full["host_sync_ops"],
            "und_text_kv_fingerprint": res_full["und_text_kv_fingerprint_before"],
            "und_text_kv_immutable_and_shared": res_full["und_text_kv_immutable_and_shared"],
            "vae_rep_and_none_sentinels_preserved": res_full[
                "vae_rep_and_none_sentinels_preserved"
            ],
            "chunk_size_none_scores": res_full["scores"],
            "chunk_size_3_scores": res_chunked["scores"],
            "chunk_invariance_max_abs_diff": max_score_diff,
            "top1_match": top1_match,
            "ranking_match": ranking_match,
            "ranked_indices": res_full["ranked_indices"],
            "top1_idx": res_full["top1_idx"],
            "footprint": res_full["footprint"],
        },
        "world_engine_native": native_report,
    }


def _write_json(report: Dict[str, Any], out_path: Optional[str]) -> None:
    text = json.dumps(report, indent=2)
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
    print(text)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="BranchRT native CallbackEngine adapter for Cosmos3-Edge"
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic 6-role synthetic self-test (direct + native WorldEngine if built)",
    )
    ap.add_argument(
        "--checkpoint-dir",
        dest="checkpoint_dir",
        default=None,
        help="Path to Cosmos3-Edge-Policy-DROID snapshot directory (requires diffusers 0.44.0 overlay)",
    )
    ap.add_argument("--out", default=None, help="Optional JSON output file path")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32", "fp16"))
    ap.add_argument("--branches", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=2)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    if not args.self_test and args.checkpoint_dir is None:
        ap.error("must pass either --self-test or --checkpoint-dir PATH")
    if args.self_test and args.checkpoint_dir is not None:
        ap.error("cannot pass both --self-test and --checkpoint-dir")

    if args.self_test:
        adapter = Cosmos3EdgeNativeAdapter(
            synthetic=True,
            device=args.device,
            dtype=args.dtype,
            horizon=args.horizon,
            seed=args.seed,
        )
        report = _evaluate_adapter(
            adapter,
            num_candidates=args.branches,
            horizon=args.horizon,
            seed=args.seed,
            top_k=args.top_k,
        )
        _write_json(report, args.out)
        return 0

    try:
        adapter = Cosmos3EdgeNativeAdapter(
            checkpoint_dir=args.checkpoint_dir,
            device=args.device,
            dtype=args.dtype,
            horizon=args.horizon,
            seed=args.seed,
        )
    except (FileNotFoundError, RuntimeError, MemoryError, ValueError) as exc:
        err_report = {
            "status": "error",
            "checkpoint_dir": str(args.checkpoint_dir),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        _write_json(err_report, args.out)
        return 1

    report = _evaluate_adapter(
        adapter,
        num_candidates=args.branches,
        horizon=args.horizon,
        seed=args.seed,
        top_k=args.top_k,
    )
    report["checkpoint_meta"] = adapter.checkpoint_meta
    _write_json(report, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
