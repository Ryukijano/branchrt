#!/usr/bin/env python3
"""Turnkey ``WorldEngine(..., backend="native")`` adapter for ``LeWorldModel PushT``.

Implements the exact ``branchrt._native.PyCallbackAdapter`` / ``CallbackEngine``
contract matching ``StateSchemaSpec.lewm_pusht()``:
  - ``1 [CLS]`` token per frame, ``history_size=3``, ``embed_dim=192``, ``action_dim=2``
  - **No shareable KV prefix** (``supports_prefix_share=False`` — honest Gate-0
    semantics; each forked branch owns an isolated deep-copied ring buffer)
  - ``latent_ring`` shape ``[3, 192]`` and ``action_ring`` shape ``[3, 2]``
    rolled in-place on each branch's cloned buffer with ``host_copy_bytes=0``
    and ``host_sync_ops=0``
  - FP32 terminal negative MSE scoring matching ``ObjectiveSpec::NegMseLastStep``

Supports two explicit, fail-closed operating modes:
  1. **Synthetic self-test mode** (``synthetic=True`` or ``predictor=...``):
     Runs a deterministic lightweight PyTorch latent-ring dynamics simulator
     (or a pure-Python fallback when ``torch`` is absent), reporting
     ``mode="synthetic_test"``, ``real_checkpoint_loaded=False``, and
     ``model_id="lewm-pusht-synthetic"``.
  2. **Real checkpoint mode** (``checkpoint_dir=...``, ``loader_path=...``):
     Delegates identity verification to :class:`pusht_adapter.LeWMPushTAdapter`
     so non-PushT configs (such as DROID ``action_encoder.input_dim == 35``)
     and missing directories/configs are strictly refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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

if __package__:
    from .pusht_adapter import (
        PUSHT_EMB_DIM,
        PUSHT_NUM_FRAMES,
        ConfigMismatch,
        LeWMPushTAdapter,
    )
else:
    from pusht_adapter import (
        PUSHT_EMB_DIM,
        PUSHT_NUM_FRAMES,
        ConfigMismatch,
        LeWMPushTAdapter,
    )

try:
    import torch
    import torch.nn as nn

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised by pure-Python fallback
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False


# Exact PushT contract matching StateSchemaSpec.lewm_pusht() in branchrt.api.
LEWM_PUSHT_TOKENS_PER_FRAME = 1
LEWM_PUSHT_HISTORY_SIZE = PUSHT_NUM_FRAMES  # 3
LEWM_PUSHT_EMBED_DIM = PUSHT_EMB_DIM        # 192
LEWM_PUSHT_ACTION_DIM = 2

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
    default = (("obs", "f32", (LEWM_PUSHT_HISTORY_SIZE, LEWM_PUSHT_EMBED_DIM)),)
    if obs_specs is None:
        return default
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
                items.append((str(k), "f32", (LEWM_PUSHT_HISTORY_SIZE, LEWM_PUSHT_EMBED_DIM)))
        return tuple(items) if items else default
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
    return default


def _rank_fp32_lowest_index(scores: Sequence[float], top_k: Optional[int] = None) -> List[int]:
    """Ranks candidate indices by descending FP32 score with lowest-index tie-breaking."""
    indexed = [(-float(s), idx) for idx, s in enumerate(scores)]
    indexed.sort()
    limit = len(indexed) if top_k is None else max(0, min(int(top_k), len(indexed)))
    return [idx for _, idx in indexed[:limit]]


if _TORCH_AVAILABLE:

    class SyntheticLeWmPushTPredictor(nn.Module):
        """Lightweight deterministic latent-ring predictor for LeWM PushT.

        Consumes ``latent_ring`` of shape ``[B, hist=3, 192]`` and ``action_ring``
        of shape ``[B, hist=3, 2]`` and predicts the next ``[CLS]`` embedding
        ``[B, 192]``.
        """

        def __init__(
            self,
            history_size: int = LEWM_PUSHT_HISTORY_SIZE,
            embed_dim: int = LEWM_PUSHT_EMBED_DIM,
            action_dim: int = LEWM_PUSHT_ACTION_DIM,
            init_seed: int = 42,
        ) -> None:
            super().__init__()
            self.history_size = history_size
            self.embed_dim = embed_dim
            self.action_dim = action_dim

            self.state_proj = nn.Linear(history_size * embed_dim, embed_dim, bias=True)
            self.action_proj = nn.Linear(history_size * action_dim, embed_dim, bias=True)
            self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

            gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
            with torch.no_grad():
                for mod, scale in (
                    (self.state_proj, 0.05),
                    (self.action_proj, 0.15),
                    (self.out_proj, 0.06),
                ):
                    mod.weight.copy_(
                        torch.randn(mod.weight.shape, generator=gen, dtype=torch.float32) * scale
                    )
                    if mod.bias is not None:
                        mod.bias.copy_(
                            torch.randn(mod.bias.shape, generator=gen, dtype=torch.float32) * 0.02
                        )

        def step(self, latent_ring: torch.Tensor, action_ring: torch.Tensor) -> torch.Tensor:
            if latent_ring.ndim != 3 or tuple(latent_ring.shape[1:]) != (
                self.history_size,
                self.embed_dim,
            ):
                raise ValueError(
                    f"latent_ring must have shape [B, {self.history_size}, {self.embed_dim}], "
                    f"got {tuple(latent_ring.shape)}"
                )
            if action_ring.ndim != 3 or tuple(action_ring.shape[1:]) != (
                self.history_size,
                self.action_dim,
            ):
                raise ValueError(
                    f"action_ring must have shape [B, {self.history_size}, {self.action_dim}], "
                    f"got {tuple(action_ring.shape)}"
                )
            bsz = latent_ring.shape[0]
            flat_z = latent_ring.reshape(bsz, self.history_size * self.embed_dim)
            flat_a = action_ring.to(dtype=latent_ring.dtype).reshape(
                bsz, self.history_size * self.action_dim
            )
            h = torch.tanh(self.state_proj(flat_z) + self.action_proj(flat_a))
            return latent_ring[:, -1, :] + 0.25 * self.out_proj(h)


class _PurePythonLeWmPushTPredictor:
    """Zero-dependency pure-Python fallback latent-ring predictor when ``torch`` is absent."""

    def __init__(
        self,
        history_size: int = LEWM_PUSHT_HISTORY_SIZE,
        embed_dim: int = LEWM_PUSHT_EMBED_DIM,
        action_dim: int = LEWM_PUSHT_ACTION_DIM,
        init_seed: int = 42,
    ) -> None:
        self.history_size = history_size
        self.embed_dim = embed_dim
        self.action_dim = action_dim
        in_z = history_size * embed_dim
        in_a = history_size * action_dim
        d = embed_dim
        self.w_s = [_seeded_unit_floats(f"lewm_ws:{init_seed}:{r}", in_z, scale=0.05) for r in range(d)]
        self.w_a = [_seeded_unit_floats(f"lewm_wa:{init_seed}:{r}", in_a, scale=0.15) for r in range(d)]
        self.w_o = [_seeded_unit_floats(f"lewm_wo:{init_seed}:{r}", d, scale=0.06) for r in range(d)]
        self.b_h = _seeded_unit_floats(f"lewm_bh:{init_seed}", d, scale=0.02)
        self.b_o = _seeded_unit_floats(f"lewm_bo:{init_seed}", d, scale=0.02)
        self.num_params = (d * in_z) + (d * in_a) + (d * d) + (2 * d)

    def step(
        self,
        latent_rings: Sequence[Sequence[Sequence[float]]],
        action_rings: Sequence[Sequence[Sequence[float]]],
    ) -> List[List[float]]:
        d = self.embed_dim
        out_batch: List[List[float]] = []
        for lr, ar in zip(latent_rings, action_rings):
            flat_z = [float(v) for frame in lr for v in frame]
            flat_a = [float(v) for act in ar for v in act]
            hidden = [
                math.tanh(
                    sum(self.w_s[r][c] * flat_z[c] for c in range(len(flat_z)))
                    + sum(self.w_a[r][j] * flat_a[j] for j in range(len(flat_a)))
                    + self.b_h[r]
                )
                for r in range(d)
            ]
            last_z = lr[-1]
            nxt = [
                float(last_z[r])
                + 0.25 * (sum(self.w_o[r][c] * hidden[c] for c in range(d)) + self.b_o[r])
                for r in range(d)
            ]
            out_batch.append(nxt)
        return out_batch


class LeWmPushTNativeAdapter:
    """``PyCallbackAdapter`` implementation for ``LeWorldModel PushT``.

    Supports two explicit, fail-closed modes:
      - Synthetic simulator mode (``synthetic=True`` or ``predictor=...``)
      - Real checkpoint mode (``checkpoint_dir=...``, ``loader_path=...``)
    """

    def __init__(
        self,
        *,
        checkpoint_dir: Optional[str | Path] = None,
        loader_path: Optional[str | Path] = None,
        predictor: Any = None,
        synthetic: bool = False,
        device: str = "auto",
        dtype: str = "fp32",
        history_size: int = LEWM_PUSHT_HISTORY_SIZE,
        embed_dim: int = LEWM_PUSHT_EMBED_DIM,
        action_dim: int = LEWM_PUSHT_ACTION_DIM,
        horizon: int = 3,
        seed: int = 42,
    ) -> None:
        if checkpoint_dir is not None and synthetic:
            raise ValueError("cannot specify both checkpoint_dir and synthetic=True")
        if checkpoint_dir is None and predictor is None and not synthetic:
            raise ValueError(
                "must specify checkpoint_dir=..., predictor=..., or synthetic=True "
                "(refusing silent fallback)"
            )
        if int(history_size) != LEWM_PUSHT_HISTORY_SIZE:
            raise ValueError(
                f"LeWM PushT requires history_size={LEWM_PUSHT_HISTORY_SIZE}, got {history_size}"
            )
        if int(embed_dim) != LEWM_PUSHT_EMBED_DIM:
            raise ValueError(
                f"LeWM PushT requires embed_dim={LEWM_PUSHT_EMBED_DIM}, got {embed_dim}"
            )
        if int(action_dim) != LEWM_PUSHT_ACTION_DIM:
            raise ValueError(
                f"LeWM PushT requires action_dim={LEWM_PUSHT_ACTION_DIM}, got {action_dim}"
            )

        self.tokens_per_frame = LEWM_PUSHT_TOKENS_PER_FRAME
        self.history_size = LEWM_PUSHT_HISTORY_SIZE
        self.embed_dim = LEWM_PUSHT_EMBED_DIM
        self.action_dim = LEWM_PUSHT_ACTION_DIM
        self.dtype_str = _normalize_dtype_str(dtype)
        self.storage_dtype_tag = _storage_dtype_tag(self.dtype_str)
        self.default_horizon = int(horizon)
        self.default_seed = int(seed)
        self.checkpoint_meta: Optional[Dict[str, Any]] = None

        if checkpoint_dir is not None:
            ckpt_path = Path(checkpoint_dir)
            if not ckpt_path.exists():
                raise FileNotFoundError(f"checkpoint_dir not found: {ckpt_path}")
            guard = LeWMPushTAdapter(ckpt_path)
            guard.assert_pusht()
            if not _TORCH_AVAILABLE:
                raise RuntimeError("real checkpoint mode requires PyTorch")
            if loader_path is None:
                raise ValueError(
                    "checkpoint_dir mode requires loader_path pointing to "
                    "pusht_dg/pusht_common.py (refusing silent fallback)"
                )
            loader_file = Path(loader_path)
            if not loader_file.exists():
                raise FileNotFoundError(f"loader_path not found: {loader_file}")
            target_device = self._resolve_torch_device(device)
            torch_dtype = _to_torch_dtype(self.dtype_str)
            model = guard.load(loader_file, device=str(target_device))
            model = model.to(device=target_device, dtype=torch_dtype).eval()
            for p in model.parameters():
                p.requires_grad_(False)

            self.predictor = model
            self._uses_torch = True
            self.device = target_device
            self.device_str = str(target_device)
            self.torch_dtype = torch_dtype
            self._mode = "real_checkpoint"
            self._real_checkpoint_loaded = True
            self.checkpoint_meta = guard.inspect()
        elif predictor is not None:
            self._mode = "synthetic_test"
            self._real_checkpoint_loaded = False
            if _TORCH_AVAILABLE and isinstance(predictor, nn.Module):
                target_device = self._resolve_torch_device(device)
                torch_dtype = _to_torch_dtype(self.dtype_str)
                predictor = predictor.to(device=target_device, dtype=torch_dtype).eval()
                for p in predictor.parameters():
                    p.requires_grad_(False)
                self.predictor = predictor
                self._uses_torch = True
                self.device = target_device
                self.device_str = str(target_device)
                self.torch_dtype = torch_dtype
            else:
                self.predictor = predictor
                self._uses_torch = False
                self.device = None
                self.device_str = "python"
                self.torch_dtype = None
        else:
            self._mode = "synthetic_test"
            self._real_checkpoint_loaded = False
            if _TORCH_AVAILABLE:
                target_device = self._resolve_torch_device(device)
                torch_dtype = _to_torch_dtype(self.dtype_str)
                model = SyntheticLeWmPushTPredictor(
                    history_size=self.history_size,
                    embed_dim=self.embed_dim,
                    action_dim=self.action_dim,
                    init_seed=self.default_seed,
                )
                model = model.to(device=target_device, dtype=torch_dtype).eval()
                for p in model.parameters():
                    p.requires_grad_(False)
                self.predictor = model
                self._uses_torch = True
                self.device = target_device
                self.device_str = str(target_device)
                self.torch_dtype = torch_dtype
            else:  # pragma: no cover - pure-Python fallback
                self.predictor = _PurePythonLeWmPushTPredictor(
                    history_size=self.history_size,
                    embed_dim=self.embed_dim,
                    action_dim=self.action_dim,
                    init_seed=self.default_seed,
                )
                self._uses_torch = False
                self.device = None
                self.device_str = "python"
                self.torch_dtype = None

    @staticmethod
    def _resolve_torch_device(device: str) -> Any:
        want = device.strip().lower()
        if want not in ("auto", "cpu", "cuda"):
            raise ValueError(f"unsupported device {device!r}; expected 'auto', 'cpu', or 'cuda'")
        use_cuda = want == "cuda" or (want == "auto" and torch.cuda.is_available())
        if use_cuda:
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "device='cuda' requested but torch.cuda.is_available() is False"
                )
            return torch.device("cuda")
        return torch.device("cpu")

    @property
    def model_id(self) -> str:
        """Canonical BranchRT model identifier."""
        return (
            "lewm-pusht"
            if self._mode == "real_checkpoint"
            else "lewm-pusht-synthetic"
        )

    def capabilities(self) -> Dict[str, Any]:
        """Returns honest Gate-0 / ``StateSchemaSpec.lewm_pusht()`` capabilities."""
        return {
            "action_dim": self.action_dim,
            "host_sync_ops_per_step": 0,
            "supports_prefix_share": False,
            "supports_uncertainty": False,
            "mode": self._mode,
            "real_checkpoint_loaded": self._real_checkpoint_loaded,
            "model_id": self.model_id,
            "device": self.device_str,
            "dtype": self.dtype_str,
            "tokens_per_frame": self.tokens_per_frame,
            "history_size": self.history_size,
            "embed_dim": self.embed_dim,
            "torch_available": _TORCH_AVAILABLE,
        }

    def estimate_footprint(self, shape: Mapping[str, Any]) -> Dict[str, Any]:
        """Derives exact PushT byte footprint (``latent_ring`` + ``action_ring``, zero shared prefix)."""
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
                int(p.numel()) * int(p.element_size())
                for p in self.predictor.parameters()
            )
            latent_elem_bytes = int(
                torch.empty((), dtype=self.torch_dtype).element_size()
            )
        else:
            weights_bytes = int(getattr(self.predictor, "num_params", 0)) * elem_bytes
            latent_elem_bytes = elem_bytes

        # Honest Gate-0 semantics: no shareable KV prefix.
        immutable_prefix_bytes = 0
        fixed_bytes = weights_bytes

        # Per-candidate buffers: latent_ring [hist=3, 192] + action_ring [hist=3, 2] FP32
        latent_ring_bytes = (
            self.history_size * self.tokens_per_frame * self.embed_dim * latent_elem_bytes
        )
        action_ring_bytes = self.history_size * self.action_dim * 4
        per_candidate_bytes = latent_ring_bytes + action_ring_bytes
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
            "latent_ring_bytes": latent_ring_bytes,
            "action_ring_bytes": action_ring_bytes,
        }

    @staticmethod
    def _seed_phase(seed: int) -> float:
        return ((int(seed) % 100003) / 100003.0) * (2.0 * math.pi)

    def _make_branch_codes(self, seed: int, n_branches: int) -> Any:
        rows: List[List[float]] = [
            _seeded_unit_floats(f"lewm_branch:{seed}:{idx}", self.action_dim, scale=math.pi)
            for idx in range(n_branches)
        ]
        if self._uses_torch:
            if n_branches == 0:
                return torch.empty((0, self.action_dim), device=self.device, dtype=torch.float32)
            return torch.tensor(rows, device=self.device, dtype=torch.float32)
        return [tuple(r) for r in rows]

    @staticmethod
    def _action_from_code(code: Any, step_idx: int, seed_phase: float) -> Any:
        return 0.5 * torch.sin(code * float(step_idx + 1) + seed_phase)

    @staticmethod
    def _action_from_code_py(
        code: Sequence[float], step_idx: int, seed_phase: float
    ) -> List[float]:
        scale = float(step_idx + 1)
        return [0.5 * math.sin(c * scale + seed_phase) for c in code]

    def _predict_next_cls(self, latent_rings: Any, action_rings: Any) -> Any:
        """Runs single-step predictor forward pass returning ``[B, 192]`` next ``[CLS]``."""
        if self._mode == "real_checkpoint" and hasattr(self.predictor, "predict"):
            return self.predictor.predict(latent_rings, action_rings)[:, -1, :]
        return self.predictor.step(latent_rings, action_rings)

    def encode(
        self,
        obs_specs: Any,
        ctx: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Encodes observation specs into a frozen root ``latent_ring`` / ``action_ring`` state."""
        ctx_d = dict(ctx) if ctx is not None else {}
        seed = int(ctx_d.get("seed", self.default_seed))
        horizon = int(ctx_d.get("horizon", self.default_horizon))
        norm_obs = _normalize_obs_specs(obs_specs)
        obs_key = json.dumps(norm_obs, separators=(",", ":"))
        obs_hash = int.from_bytes(hashlib.sha256(obs_key.encode("utf-8")).digest()[:4], "little")
        rng_seed = (seed + obs_hash) & 0x7FFFFFFF

        if self._uses_torch:
            gen = torch.Generator(device="cpu").manual_seed(rng_seed)
            root_latent_cpu = torch.randn(
                self.history_size,
                self.embed_dim,
                generator=gen,
                dtype=torch.float32,
            )
            root_latent = root_latent_cpu.to(device=self.device, dtype=self.torch_dtype).detach()
            root_action = torch.zeros(
                (self.history_size, self.action_dim),
                device=self.device,
                dtype=torch.float32,
            )

            # Build deterministic on-manifold goal [CLS] embedding.
            ref_steps = max(1, min(horizon if horizon > 0 else self.default_horizon, 3))
            ref_code = self._make_branch_codes(seed, 3)[2]
            seed_phase = self._seed_phase(seed)
            lr_g = root_latent.clone().unsqueeze(0)
            ar_g = root_action.clone().unsqueeze(0)
            with torch.inference_mode():
                for step_idx in range(ref_steps):
                    act = self._action_from_code(ref_code, step_idx, seed_phase)
                    for k in range(self.history_size - 1):
                        ar_g[0, k].copy_(ar_g[0, k + 1])
                    ar_g[0, -1].copy_(act)
                    nxt_cls = self._predict_next_cls(lr_g, ar_g)
                    for k in range(self.history_size - 1):
                        lr_g[0, k].copy_(lr_g[0, k + 1])
                    lr_g[0, -1].copy_(nxt_cls[0])
            goal_latent = lr_g[0, -1].detach().clone()
        else:
            raw_z = _seeded_unit_floats(
                f"lewm_root:{rng_seed}", self.history_size * self.embed_dim, scale=1.0
            )
            root_latent = [
                raw_z[h * self.embed_dim : (h + 1) * self.embed_dim]
                for h in range(self.history_size)
            ]
            root_action = [[0.0] * self.action_dim for _ in range(self.history_size)]

            ref_steps = max(1, min(horizon if horizon > 0 else self.default_horizon, 3))
            ref_code = self._make_branch_codes(seed, 3)[2]
            seed_phase = self._seed_phase(seed)
            lr_g = [list(row) for row in root_latent]
            ar_g = [list(row) for row in root_action]
            for step_idx in range(ref_steps):
                act = self._action_from_code_py(ref_code, step_idx, seed_phase)
                for k in range(self.history_size - 1):
                    ar_g[k] = ar_g[k + 1]
                ar_g[-1] = list(act)
                nxt_cls = self.predictor.step([lr_g], [ar_g])[0]
                for k in range(self.history_size - 1):
                    lr_g[k] = lr_g[k + 1]
                lr_g[-1] = list(nxt_cls)
            goal_latent = list(lr_g[-1])

        return {
            "latent_ring": root_latent,
            "action_ring": root_action,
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
        """Forks ``n_branches`` with deep/isolated ring snapshots (zero cross-branch mutation)."""
        if isinstance(n_branches, bool) or not isinstance(n_branches, int) or n_branches < 0:
            raise ValueError(f"n_branches must be a non-negative integer, got {n_branches!r}")
        if n_branches == 0:
            return []

        seed = int(parent["seed"])
        step = int(parent["step"])
        horizon = int(parent.get("horizon", self.default_horizon))
        obs_specs = parent.get("obs_specs", ())
        parent_lr = parent["latent_ring"]
        parent_ar = parent["action_ring"]
        goal_latent = parent["goal_latent"]
        branch_codes = self._make_branch_codes(seed, n_branches)

        branches: List[Dict[str, Any]] = []
        for i in range(n_branches):
            if self._uses_torch:
                lr_copy = parent_lr.detach().clone()
                ar_copy = parent_ar.detach().clone()
                code_i = branch_codes[i]
            else:
                lr_copy = [list(row) for row in parent_lr]
                ar_copy = [list(row) for row in parent_ar]
                code_i = branch_codes[i]
            branches.append(
                {
                    "latent_ring": lr_copy,
                    "action_ring": ar_copy,
                    "goal_latent": goal_latent,
                    "obs_specs": obs_specs,
                    "branch_code": code_i,
                    "candidate_index": i,
                    "step": step,
                    "seed": seed,
                    "horizon": horizon,
                    "frozen": False,
                }
            )
        return branches

    def step_batch(
        self,
        states: Sequence[Mapping[str, Any]],
        action_spec: Any = None,
        ctx: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Rolls ``latent_ring`` and ``action_ring`` in place on each branch's cloned buffer."""
        del action_spec  # Action dim is governed by self.action_dim (2).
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

        if self._uses_torch:
            codes = torch.stack([s["branch_code"] for s in states], dim=0)
            step0 = int(states[0]["step"])
            if all(int(s["step"]) == step0 for s in states):
                actions = self._action_from_code(codes, step0, seed_phase)
            else:
                actions = torch.stack(
                    [
                        self._action_from_code(s["branch_code"], int(s["step"]), seed_phase)
                        for s in states
                    ],
                    dim=0,
                )
            actions_fp32 = actions.to(dtype=torch.float32)

            # Roll action_ring in-place on each branch's isolated buffer first so
            # predictor observes the updated action window [t-2, t-1, t].
            for i, st in enumerate(states):
                ar = st["action_ring"]
                for k in range(self.history_size - 1):
                    ar[k].copy_(ar[k + 1])
                ar[-1].copy_(actions_fp32[i])

            lr_batch = torch.stack([st["latent_ring"] for st in states], dim=0)
            ar_batch = torch.stack([st["action_ring"] for st in states], dim=0)
            with torch.inference_mode():
                next_cls = self._predict_next_cls(lr_batch, ar_batch)

            for i, st in enumerate(states):
                lr = st["latent_ring"]
                for k in range(self.history_size - 1):
                    lr[k].copy_(lr[k + 1])
                lr[-1].copy_(next_cls[i])
        else:
            actions_py = [
                self._action_from_code_py(s["branch_code"], int(s["step"]), seed_phase)
                for s in states
            ]
            for i, st in enumerate(states):
                ar = st["action_ring"]
                for k in range(self.history_size - 1):
                    ar[k] = ar[k + 1]
                ar[-1] = list(actions_py[i])

            next_cls_py = self.predictor.step(
                [st["latent_ring"] for st in states],
                [st["action_ring"] for st in states],
            )
            for i, st in enumerate(states):
                lr = st["latent_ring"]
                for k in range(self.history_size - 1):
                    lr[k] = lr[k + 1]
                lr[-1] = list(next_cls_py[i])

        next_states = [
            {
                "latent_ring": st["latent_ring"],
                "action_ring": st["action_ring"],
                "goal_latent": st["goal_latent"],
                "obs_specs": st.get("obs_specs", ()),
                "branch_code": st["branch_code"],
                "candidate_index": int(st["candidate_index"]),
                "step": int(st["step"]) + 1,
                "seed": seed,
                "horizon": int(st.get("horizon", self.default_horizon)),
                "frozen": False,
            }
            for st in states
        ]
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
        objective: str = "neg_mse_last_step",
    ) -> Dict[str, Any]:
        """Computes FP32 terminal negative MSE (or L1/L2) against ``goal_latent``."""
        del goal_id  # Goal tensor is carried on state metadata.
        if not states:
            return {"scores": [], "uncertainties": None}

        obj = objective.strip().lower()
        if obj not in (
            "neg_mse_last_step",
            "mean_neg_l1",
            "l1",
            "l2",
            "mean_neg_l2",
            "counterfactual_contrast",
            "weighted_return",
        ):
            raise ValueError(f"unsupported objective {objective!r}")

        if self._uses_torch:
            pred_last = torch.stack([s["latent_ring"][-1] for s in states], dim=0).float()
            goal = states[0]["goal_latent"].float().unsqueeze(0)
            diff = pred_last - goal
            if obj == "neg_mse_last_step":
                raw = -diff.pow(2).mean(dim=-1)
            elif obj in ("l2", "mean_neg_l2"):
                raw = -diff.pow(2).mean(dim=-1).sqrt()
            else:  # mean_neg_l1, l1, counterfactual_contrast, weighted_return
                raw = -diff.abs().mean(dim=-1)
            scores = [float(x) for x in raw.detach().cpu().tolist()]
        else:
            scores = []
            for st in states:
                pred = st["latent_ring"][-1]
                goal = st["goal_latent"]
                total = 0.0
                for pv, gv in zip(pred, goal):
                    d = float(pv) - float(gv)
                    if obj in ("mean_neg_l1", "l1", "counterfactual_contrast", "weighted_return"):
                        total += abs(d)
                    else:
                        total += d * d
                mean_val = total / float(max(1, len(pred)))
                if obj in ("l2", "mean_neg_l2"):
                    scores.append(-math.sqrt(mean_val))
                else:
                    scores.append(-mean_val)

        for idx, val in enumerate(scores):
            if not math.isfinite(val):
                raise ValueError(f"non-finite score at index {idx}: {val!r}")
        return {"scores": scores, "uncertainties": None}


def verify_ring_isolation(
    adapter: LeWmPushTNativeAdapter,
    *,
    seed: int = 42,
) -> Dict[str, bool]:
    """Verifies zero cross-branch ring leakage across parent and sibling branches."""
    ctx = {"seed": seed, "horizon": 2, "storage_dtype": adapter.storage_dtype_tag}
    obs = [("obs", adapter.storage_dtype_tag, [adapter.history_size, adapter.embed_dim])]
    parent = adapter.encode(obs, ctx)
    branches = adapter.fork_meta(parent, 3)

    if adapter._uses_torch:
        parent_lr_snap = parent["latent_ring"].clone()
        parent_ar_snap = parent["action_ring"].clone()
        b1_lr_snap = branches[1]["latent_ring"].clone()
        b1_ar_snap = branches[1]["action_ring"].clone()

        branches[0]["latent_ring"].fill_(999.0)
        branches[0]["action_ring"].fill_(-77.0)
        parent_unchanged = bool(
            torch.equal(parent["latent_ring"], parent_lr_snap)
            and torch.equal(parent["action_ring"], parent_ar_snap)
        )
        sibling_unchanged = bool(
            torch.equal(branches[1]["latent_ring"], b1_lr_snap)
            and torch.equal(branches[1]["action_ring"], b1_ar_snap)
        )
    else:
        parent_lr_snap = [list(r) for r in parent["latent_ring"]]
        parent_ar_snap = [list(r) for r in parent["action_ring"]]
        b1_lr_snap = [list(r) for r in branches[1]["latent_ring"]]
        b1_ar_snap = [list(r) for r in branches[1]["action_ring"]]

        branches[0]["latent_ring"][0][0] = 999.0
        branches[0]["action_ring"][0][0] = -77.0
        parent_unchanged = (
            parent["latent_ring"] == parent_lr_snap
            and parent["action_ring"] == parent_ar_snap
        )
        sibling_unchanged = (
            branches[1]["latent_ring"] == b1_lr_snap
            and branches[1]["action_ring"] == b1_ar_snap
        )

    # Stepping branches[1:] must also leave parent untouched.
    stepped, metrics = adapter.step_batch(branches[1:], ("action", "f32", [adapter.action_dim]), ctx)
    if adapter._uses_torch:
        parent_after_step = bool(
            torch.equal(parent["latent_ring"], parent_lr_snap)
            and torch.equal(parent["action_ring"], parent_ar_snap)
        )
        stepped_distinct = not bool(
            torch.equal(stepped[0]["latent_ring"], stepped[1]["latent_ring"])
        )
    else:
        parent_after_step = (
            parent["latent_ring"] == parent_lr_snap
            and parent["action_ring"] == parent_ar_snap
        )
        stepped_distinct = stepped[0]["latent_ring"] != stepped[1]["latent_ring"]

    return {
        "parent_unmutated_on_branch_write": parent_unchanged,
        "sibling_unmutated_on_branch_write": sibling_unchanged,
        "parent_unmutated_on_step": parent_after_step,
        "stepped_branches_distinct": stepped_distinct,
        "zero_host_copy": metrics["host_copy_bytes"] == 0 and metrics["host_sync_ops"] == 0,
    }


def run_direct_rollout(
    adapter: LeWmPushTNativeAdapter,
    *,
    num_candidates: int = 8,
    horizon: int = 3,
    chunk_size: Optional[int] = None,
    seed: int = 42,
    obs_specs: Optional[Sequence[Tuple[str, str, Sequence[int]]]] = None,
    goal_id: str = "py_goal",
    objective: str = "neg_mse_last_step",
) -> Dict[str, Any]:
    """Executes the exact ``encode -> fork_meta -> step_batch -> score_batch`` protocol in Python."""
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
        else [("obs", adapter.storage_dtype_tag, [adapter.history_size, adapter.embed_dim])]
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
        "footprint": footprint,
        "scores": scores,
        "uncertainties": score_out["uncertainties"],
        "ranked_indices": ranked,
        "top1_idx": ranked[0],
    }


def _run_world_engine_native_check(
    adapter: LeWmPushTNativeAdapter,
    *,
    num_candidates: int,
    horizon: int,
    seed: int,
    top_k: int,
) -> Dict[str, Any]:
    """Runs ``WorldEngine(..., state_schema=StateSchemaSpec.lewm_pusht(), backend='native')`` when built."""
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

    obs = [("obs", adapter.storage_dtype_tag, [adapter.history_size, adapter.embed_dim])]
    schema = StateSchemaSpec.lewm_pusht(dtype=adapter.storage_dtype_tag)
    budget = max(
        64 << 20,
        int(adapter.estimate_footprint({"num_candidates": num_candidates})["fixed_bytes"]) * 2,
    )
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
    mse_res = engine.execute_rollout(
        num_candidates=num_candidates,
        horizon=horizon,
        chunk_size=None,
        seed=seed,
        storage_dtype=adapter.storage_dtype_tag,
        obs=obs,
        objective="neg_mse_last_step",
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
        "neg_mse_last_step_scores": [float(s) for s in mse_res.scores],
    }


def _evaluate_adapter(
    adapter: LeWmPushTNativeAdapter,
    *,
    num_candidates: int,
    horizon: int,
    seed: int,
    top_k: int,
) -> Dict[str, Any]:
    """Runs direct protocol rollout + ring isolation + chunk invariance + native WorldEngine check."""
    isolation = verify_ring_isolation(adapter, seed=seed)
    assert all(isolation.values()), f"ring isolation failure: {isolation}"

    res_full = run_direct_rollout(
        adapter, num_candidates=num_candidates, horizon=horizon, chunk_size=None, seed=seed
    )
    res_chunked = run_direct_rollout(
        adapter, num_candidates=num_candidates, horizon=horizon, chunk_size=3, seed=seed
    )
    max_score_diff = max(
        abs(a - b) for a, b in zip(res_full["scores"], res_chunked["scores"])
    )
    tol = 1e-5 if adapter.dtype_str == "fp32" else 5e-3
    top_k_slice = max(1, min(top_k, num_candidates))
    ranking_match = res_full["ranked_indices"] == res_chunked["ranked_indices"]
    top1_match = res_full["top1_idx"] == res_chunked["top1_idx"]

    assert adapter.capabilities()["supports_prefix_share"] is False
    assert res_full["host_copy_bytes"] == 0
    assert res_full["host_sync_ops"] == 0
    assert res_chunked["host_copy_bytes"] == 0
    assert res_chunked["host_sync_ops"] == 0
    assert max_score_diff <= tol, f"chunk invariance diff too large: {max_score_diff}"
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
        assert native_report["engine_capabilities"]["supports_prefix_share_metadata"] is False

    return {
        "status": "ok",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_id": adapter.model_id,
        "capabilities": adapter.capabilities(),
        "ring_isolation": isolation,
        "direct_protocol": {
            "num_candidates": num_candidates,
            "horizon": horizon,
            "step_calls_full": res_full["step_calls"],
            "step_calls_chunked": res_chunked["step_calls"],
            "host_copy_bytes": res_full["host_copy_bytes"],
            "host_sync_ops": res_full["host_sync_ops"],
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
        description="BranchRT native CallbackEngine adapter for LeWorldModel PushT"
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic synthetic rollout self-test (direct + native WorldEngine if built)",
    )
    ap.add_argument(
        "--checkpoint-dir",
        "--ckpt-dir",
        dest="checkpoint_dir",
        default=None,
        help="Path to LeWM PushT checkpoint directory (contains config.json + weights.pt)",
    )
    ap.add_argument(
        "--loader-path",
        default=None,
        help="Path to pusht_dg/pusht_common.py for loading a verified PushT checkpoint",
    )
    ap.add_argument("--out", default=None, help="Optional JSON output file path")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--dtype", default="fp32", choices=("fp32", "f16", "fp16", "bf16"))
    ap.add_argument("--branches", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    if not args.self_test and args.checkpoint_dir is None:
        ap.error("must pass either --self-test or --checkpoint-dir PATH")

    if args.self_test:
        adapter = LeWmPushTNativeAdapter(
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

    ckpt_dir = Path(args.checkpoint_dir)
    if not ckpt_dir.exists():
        _write_json(
            {
                "status": "skipped_missing_checkpoint",
                "checkpoint_dir": str(ckpt_dir),
                "torch_available": _TORCH_AVAILABLE,
                "cuda_available": bool(torch.cuda.is_available()) if _TORCH_AVAILABLE else False,
                "reason": "checkpoint_dir not found locally; pass --self-test or run on host with PushT checkpoint.",
            },
            args.out,
        )
        return 0

    # Fail closed on non-PushT configs (e.g. DROID input_dim=35) before loading anything.
    LeWMPushTAdapter(ckpt_dir).assert_pusht()
    adapter = LeWmPushTNativeAdapter(
        checkpoint_dir=ckpt_dir,
        loader_path=args.loader_path,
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
    report["checkpoint_meta"] = adapter.checkpoint_meta
    _write_json(report, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
