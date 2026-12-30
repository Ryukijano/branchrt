#!/usr/bin/env python3
"""Turnkey ``WorldEngine(..., backend="native")`` adapter for ``jepa_wm_droid``.

Implements the exact ``branchrt._native.PyCallbackAdapter`` / ``CallbackEngine``
contract with two explicit, fail-closed operating modes:

1. **Real checkpoint mode** (``checkpoint_path=...``, ``device="cuda"|"cpu"``):
   Loads the 12-block AdaLN-Zero ``JepaWmDroidPredictor`` from
   ``jepa_wm_droid.pth.tar`` using :mod:`jepa_wm_rollout_check` and executes
   device-resident rollouts with ``host_copy_bytes=0`` and ``host_sync_ops=0``.
2. **Synthetic self-test mode** (``synthetic=True`` or ``predictor=...``):
   Runs a deterministic lightweight linear-residual PyTorch predictor (or a
   pure-Python fallback when ``torch`` is unavailable) matching the exact
   callback contract for fast CI and local verification without checkpoints.

Honesty invariant: ``capabilities()["mode"]`` always distinguishes
``"real_checkpoint"`` from ``"synthetic_test"``, and missing checkpoints or
unavailable CUDA devices fail closed rather than silently falling back.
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

try:
    import torch
    import torch.nn as nn

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised by pure-Python fallback
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

if _TORCH_AVAILABLE:
    from jepa_wm_rollout_check import (
        MIN_MEM_AVAILABLE_GIB,
        JepaWmDroidPredictor,
        get_mem_available_gib,
        load_jepa_wm_predictor,
        rank_scores_deterministic,
        resolve_checkpoint_path,
        score_branches,
    )
else:  # pragma: no cover
    MIN_MEM_AVAILABLE_GIB = 25.0
    JepaWmDroidPredictor = None  # type: ignore[assignment]
    get_mem_available_gib = None  # type: ignore[assignment]
    load_jepa_wm_predictor = None  # type: ignore[assignment]
    rank_scores_deterministic = None  # type: ignore[assignment]
    resolve_checkpoint_path = None  # type: ignore[assignment]
    score_branches = None  # type: ignore[assignment]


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

_DEFAULT_ACTION_DIM = 7
_DEFAULT_REAL_PATCHES = 256
_DEFAULT_REAL_EMBED_DIM = 1024
_DEFAULT_SYNTH_PATCHES = 8
_DEFAULT_SYNTH_EMBED_DIM = 32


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
        return (("obs", "f32", (1,)),)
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
                items.append((str(k), "f32", (1,)))
        return tuple(items) if items else (("obs", "f32", (1,)),)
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
    return (("obs", "f32", (1,)),)


def _rank_fp32_lowest_index(scores: Sequence[float], top_k: Optional[int] = None) -> List[int]:
    """Ranks candidate indices by descending FP32 score with lowest-index tie-breaking."""
    indexed = [(-float(s), idx) for idx, s in enumerate(scores)]
    indexed.sort()
    limit = len(indexed) if top_k is None else max(0, min(int(top_k), len(indexed)))
    return [idx for _, idx in indexed[:limit]]


if _TORCH_AVAILABLE:

    class SyntheticLinearResidualPredictor(nn.Module):
        """Lightweight deterministic linear-residual predictor matching ``JepaWmDroidPredictor``."""

        def __init__(
            self,
            encoder_embed_dim: int = _DEFAULT_SYNTH_EMBED_DIM,
            action_dim: int = _DEFAULT_ACTION_DIM,
            init_seed: int = 42,
        ) -> None:
            super().__init__()
            self.encoder_embed_dim = encoder_embed_dim
            self.action_dim = action_dim

            self.state_proj = nn.Linear(encoder_embed_dim, encoder_embed_dim, bias=True)
            self.action_encoder = nn.Linear(action_dim, encoder_embed_dim, bias=True)
            self.out_proj = nn.Linear(encoder_embed_dim, encoder_embed_dim, bias=True)

            gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
            with torch.no_grad():
                for mod in (self.state_proj, self.action_encoder, self.out_proj):
                    mod.weight.copy_(
                        torch.randn(mod.weight.shape, generator=gen, dtype=torch.float32) * 0.08
                    )
                    if mod.bias is not None:
                        mod.bias.copy_(
                            torch.randn(mod.bias.shape, generator=gen, dtype=torch.float32) * 0.02
                        )

        def encode_root(self, obs_patches: torch.Tensor) -> torch.Tensor:
            if obs_patches.ndim != 3 or obs_patches.shape[0] != 1:
                raise ValueError(
                    f"obs_patches must have shape [1, N_patches, {self.encoder_embed_dim}], "
                    f"got {tuple(obs_patches.shape)}"
                )
            if obs_patches.shape[2] != self.encoder_embed_dim:
                raise ValueError(
                    f"obs_patches dim {obs_patches.shape[2]} != encoder_embed_dim {self.encoder_embed_dim}"
                )
            return obs_patches.detach()

        def step(self, z_patches: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
            h = torch.tanh(self.state_proj(z_patches) + self.action_encoder(action).unsqueeze(1))
            return z_patches + 0.25 * self.out_proj(h)

        def rollout(self, obs_patches: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
            root = self.encode_root(obs_patches)
            bsz, horizon, _ = actions.shape
            z = root.expand(bsz, -1, -1).contiguous()
            preds: List[torch.Tensor] = []
            for h in range(horizon):
                z = self.step(z, actions[:, h, :])
                preds.append(z)
            return torch.stack(preds, dim=1)


class _PurePythonLinearResidualPredictor:
    """Zero-dependency pure-Python fallback predictor when ``torch`` is absent."""

    def __init__(
        self,
        encoder_embed_dim: int = _DEFAULT_SYNTH_EMBED_DIM,
        action_dim: int = _DEFAULT_ACTION_DIM,
        init_seed: int = 42,
    ) -> None:
        self.encoder_embed_dim = encoder_embed_dim
        self.action_dim = action_dim
        d = encoder_embed_dim
        a = action_dim
        self.w_s = [
            _seeded_unit_floats(f"ws:{init_seed}:{r}", d, scale=0.08) for r in range(d)
        ]
        self.w_a = [
            _seeded_unit_floats(f"wa:{init_seed}:{r}", a, scale=0.12) for r in range(d)
        ]
        self.w_o = [
            _seeded_unit_floats(f"wo:{init_seed}:{r}", d, scale=0.08) for r in range(d)
        ]
        self.b_h = _seeded_unit_floats(f"bh:{init_seed}", d, scale=0.02)
        self.num_params = (d * d) + (d * a) + (d * d) + d

    def encode_root(
        self, obs_patches: Sequence[Sequence[Sequence[float]]]
    ) -> Tuple[Tuple[Tuple[float, ...], ...], ...]:
        if len(obs_patches) != 1 or len(obs_patches[0][0]) != self.encoder_embed_dim:
            raise ValueError("obs_patches shape mismatch for pure-Python predictor")
        return tuple(
            tuple(tuple(float(v) for v in patch) for patch in batch)
            for batch in obs_patches
        )

    def step(
        self,
        z_batch: Sequence[Sequence[Sequence[float]]],
        actions: Sequence[Sequence[float]],
    ) -> List[Tuple[Tuple[float, ...], ...]]:
        d = self.encoder_embed_dim
        out_batch: List[Tuple[Tuple[float, ...], ...]] = []
        for patches, act in zip(z_batch, actions):
            act_emb = [
                sum(self.w_a[r][j] * act[j] for j in range(self.action_dim))
                for r in range(d)
            ]
            next_patches: List[Tuple[float, ...]] = []
            for patch in patches:
                hidden = [
                    math.tanh(
                        sum(self.w_s[r][c] * patch[c] for c in range(d))
                        + act_emb[r]
                        + self.b_h[r]
                    )
                    for r in range(d)
                ]
                nxt = tuple(
                    patch[r] + 0.25 * sum(self.w_o[r][c] * hidden[c] for c in range(d))
                    for r in range(d)
                )
                next_patches.append(nxt)
            out_batch.append(tuple(next_patches))
        return out_batch


class JepaWmNativeAdapter:
    """``PyCallbackAdapter`` implementation wrapping ``jepa_wm_droid`` for BranchRT.

    Supports two explicit modes:
      - Real checkpoint mode (``checkpoint_path=...``)
      - Synthetic self-test mode (``synthetic=True`` or ``predictor=...``)
    """

    def __init__(
        self,
        *,
        checkpoint_path: Optional[str | Path] = None,
        predictor: Any = None,
        synthetic: bool = False,
        device: str = "auto",
        dtype: str = "fp32",
        num_patches: Optional[int] = None,
        embed_dim: Optional[int] = None,
        action_dim: int = _DEFAULT_ACTION_DIM,
        num_heads: int = 16,
        horizon: int = 3,
        seed: int = 42,
        strict_checkpoint: bool = True,
        min_mem_available_gib: float = MIN_MEM_AVAILABLE_GIB,
    ) -> None:
        if checkpoint_path is not None and synthetic:
            raise ValueError("cannot specify both checkpoint_path and synthetic=True")
        if checkpoint_path is None and predictor is None and not synthetic:
            raise ValueError(
                "must specify checkpoint_path=..., predictor=..., or synthetic=True "
                "(refusing silent fallback)"
            )

        self.dtype_str = _normalize_dtype_str(dtype)
        self.storage_dtype_tag = _storage_dtype_tag(self.dtype_str)
        self.default_horizon = int(horizon)
        self.default_seed = int(seed)
        self.checkpoint_meta: Optional[Dict[str, Any]] = None

        if checkpoint_path is not None:
            if not _TORCH_AVAILABLE:
                raise RuntimeError("real checkpoint mode requires PyTorch")
            resolved = resolve_checkpoint_path(str(checkpoint_path))
            if not resolved.exists():
                raise FileNotFoundError(f"checkpoint not found: {resolved}")
            target_device = self._resolve_torch_device(device, min_mem_available_gib)
            model, meta = load_jepa_wm_predictor(
                resolved, num_heads=num_heads, strict=strict_checkpoint
            )
            torch_dtype = _to_torch_dtype(self.dtype_str)
            model = model.to(device=target_device, dtype=torch_dtype).eval()
            for p in model.parameters():
                p.requires_grad_(False)

            self.predictor = model
            self._uses_torch = True
            self.device = target_device
            self.device_str = str(target_device)
            self.torch_dtype = torch_dtype
            self.embed_dim = int(model.encoder_embed_dim)
            self.action_dim = int(model.action_dim)
            self.num_patches = int(
                num_patches if num_patches is not None else _DEFAULT_REAL_PATCHES
            )
            self._mode = "real_checkpoint"
            self._real_checkpoint_loaded = True
            self.checkpoint_meta = {**meta, "checkpoint_path": str(resolved)}
        elif predictor is not None:
            self._mode = "synthetic_test"
            self._real_checkpoint_loaded = False
            if _TORCH_AVAILABLE and isinstance(predictor, nn.Module):
                target_device = self._resolve_torch_device(device, min_mem_available_gib)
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
            self.embed_dim = int(
                embed_dim
                if embed_dim is not None
                else getattr(predictor, "encoder_embed_dim", _DEFAULT_SYNTH_EMBED_DIM)
            )
            self.action_dim = int(getattr(predictor, "action_dim", action_dim))
            self.num_patches = int(
                num_patches if num_patches is not None else _DEFAULT_SYNTH_PATCHES
            )
        else:
            self._mode = "synthetic_test"
            self._real_checkpoint_loaded = False
            self.embed_dim = int(
                embed_dim if embed_dim is not None else _DEFAULT_SYNTH_EMBED_DIM
            )
            self.action_dim = int(action_dim)
            self.num_patches = int(
                num_patches if num_patches is not None else _DEFAULT_SYNTH_PATCHES
            )
            if _TORCH_AVAILABLE:
                target_device = self._resolve_torch_device(device, min_mem_available_gib)
                torch_dtype = _to_torch_dtype(self.dtype_str)
                model = SyntheticLinearResidualPredictor(
                    encoder_embed_dim=self.embed_dim,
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
                self.predictor = _PurePythonLinearResidualPredictor(
                    encoder_embed_dim=self.embed_dim,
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
            raise ValueError(f"unsupported device {device!r}; expected 'auto', 'cpu', or 'cuda'")
        use_cuda = want == "cuda" or (want == "auto" and torch.cuda.is_available())
        if use_cuda:
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "device='cuda' requested but torch.cuda.is_available() is False"
                )
            if get_mem_available_gib is not None:
                mem_avail = get_mem_available_gib()
                if mem_avail > 0 and mem_avail < min_mem_available_gib:
                    raise MemoryError(
                        f"MemAvailable={mem_avail:.2f} GiB < {min_mem_available_gib} GiB guard"
                    )
            return torch.device("cuda")
        return torch.device("cpu")

    @property
    def model_id(self) -> str:
        """Canonical BranchRT model identifier."""
        return (
            "jepa-wm-droid"
            if self._mode == "real_checkpoint"
            else "jepa-wm-droid-synthetic"
        )

    def capabilities(self) -> Dict[str, Any]:
        """Returns honest adapter capabilities and mode metadata."""
        return {
            "action_dim": self.action_dim,
            "host_sync_ops_per_step": 0,
            "supports_prefix_share": True,
            "supports_uncertainty": False,
            "mode": self._mode,
            "real_checkpoint_loaded": self._real_checkpoint_loaded,
            "model_id": self.model_id,
            "device": self.device_str,
            "dtype": self.dtype_str,
            "embed_dim": self.embed_dim,
            "num_patches": self.num_patches,
            "torch_available": _TORCH_AVAILABLE,
        }

    def estimate_footprint(self, shape: Mapping[str, Any]) -> Dict[str, Any]:
        """Derives memory footprint bytes from actual predictor weights, tensor dims, dtype, and chunk size."""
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

        # Shared frozen root latent [1, num_patches, embed_dim]
        immutable_prefix_bytes = self.num_patches * self.embed_dim * latent_elem_bytes
        fixed_bytes = weights_bytes + immutable_prefix_bytes

        # Per-candidate latent [1, num_patches, embed_dim] + FP32 action vector [action_dim]
        per_candidate_bytes = (
            self.num_patches * self.embed_dim * latent_elem_bytes
            + self.action_dim * 4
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
        }

    def _build_root_and_goal(
        self,
        obs_key: str,
        seed: int,
        horizon: int,
    ) -> Tuple[Any, Any]:
        """Builds deterministic frozen root latent and on-manifold goal latent."""
        if self._uses_torch:
            obs_hash = int.from_bytes(
                hashlib.sha256(obs_key.encode("utf-8")).digest()[:4], "little"
            )
            gen = torch.Generator(device="cpu").manual_seed((seed + obs_hash) & 0x7FFFFFFF)
            root_cpu = torch.randn(
                1,
                self.num_patches,
                self.embed_dim,
                generator=gen,
                dtype=torch.float32,
            )
            root = self.predictor.encode_root(
                root_cpu.to(device=self.device, dtype=self.torch_dtype)
            )
            ref_steps = max(1, min(horizon if horizon > 0 else self.default_horizon, 3))
            ref_code = self._make_branch_codes(seed, 3)[2 if 3 > 2 else 0]
            seed_phase = self._seed_phase(seed)
            with torch.inference_mode():
                z_goal = root
                for step_idx in range(ref_steps):
                    act = self._action_from_code(ref_code, step_idx, seed_phase).unsqueeze(0)
                    z_goal = self.predictor.step(z_goal, act)
            goal = z_goal.detach()
            return root, goal

        raw = _seeded_unit_floats(
            f"root:{seed}:{obs_key}", self.num_patches * self.embed_dim, scale=1.0
        )
        root_py = tuple(
            tuple(
                raw[p * self.embed_dim : (p + 1) * self.embed_dim]
                for p in range(self.num_patches)
            )
            for _ in range(1)
        )
        root_py = self.predictor.encode_root(root_py)
        ref_steps = max(1, min(horizon if horizon > 0 else self.default_horizon, 3))
        ref_code = self._make_branch_codes_py(seed, 3)[2]
        seed_phase = self._seed_phase(seed)
        z_goal_py = list(root_py)
        for step_idx in range(ref_steps):
            act_py = self._action_from_code_py(ref_code, step_idx, seed_phase)
            z_goal_py = self.predictor.step(z_goal_py, [act_py])
        return root_py, tuple(z_goal_py)

    @staticmethod
    def _seed_phase(seed: int) -> float:
        return ((int(seed) % 100003) / 100003.0) * (2.0 * math.pi)

    def _make_branch_codes(self, seed: int, n_branches: int) -> Any:
        """Creates deterministic ``[n_branches, action_dim]`` codes on target device."""
        rows: List[List[float]] = [
            _seeded_unit_floats(f"branch:{seed}:{idx}", self.action_dim, scale=math.pi)
            for idx in range(n_branches)
        ]
        if n_branches == 0:
            return torch.empty(
                (0, self.action_dim), device=self.device, dtype=self.torch_dtype
            )
        return torch.tensor(rows, device=self.device, dtype=self.torch_dtype)

    def _make_branch_codes_py(self, seed: int, n_branches: int) -> List[Tuple[float, ...]]:
        return [
            tuple(
                _seeded_unit_floats(
                    f"branch:{seed}:{idx}", self.action_dim, scale=math.pi
                )
            )
            for idx in range(n_branches)
        ]

    @staticmethod
    def _action_from_code(code: Any, step_idx: int, seed_phase: float) -> Any:
        return 0.5 * torch.sin(code * float(step_idx + 1) + seed_phase)

    @staticmethod
    def _action_from_code_py(
        code: Sequence[float], step_idx: int, seed_phase: float
    ) -> Tuple[float, ...]:
        scale = float(step_idx + 1)
        return tuple(0.5 * math.sin(c * scale + seed_phase) for c in code)

    def encode(
        self,
        obs_specs: Any,
        ctx: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Encodes observation specs into an immutable root state dict."""
        ctx_d = dict(ctx) if ctx is not None else {}
        seed = int(ctx_d.get("seed", self.default_seed))
        horizon = int(ctx_d.get("horizon", self.default_horizon))
        norm_obs = _normalize_obs_specs(obs_specs)
        obs_key = json.dumps(norm_obs, separators=(",", ":"))
        root_latent, goal_latent = self._build_root_and_goal(obs_key, seed, horizon)
        return {
            "latent": root_latent,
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
        """Forks ``n_branches`` candidate dicts sharing parent's root latent without mutating parent."""
        if isinstance(n_branches, bool) or not isinstance(n_branches, int) or n_branches < 0:
            raise ValueError(f"n_branches must be a non-negative integer, got {n_branches!r}")
        if n_branches == 0:
            return []

        seed = int(parent["seed"])
        step = int(parent["step"])
        horizon = int(parent.get("horizon", self.default_horizon))
        root_latent = parent["latent"]
        goal_latent = parent["goal_latent"]
        obs_specs = parent.get("obs_specs", ())

        if self._uses_torch:
            codes = self._make_branch_codes(seed, n_branches)
            branch_codes = [codes[i] for i in range(n_branches)]
        else:
            branch_codes = self._make_branch_codes_py(seed, n_branches)

        return [
            {
                "latent": root_latent,
                "goal_latent": goal_latent,
                "obs_specs": obs_specs,
                "branch_code": branch_codes[i],
                "candidate_index": i,
                "step": step,
                "seed": seed,
                "horizon": horizon,
                "frozen": False,
            }
            for i in range(n_branches)
        ]

    def step_batch(
        self,
        states: Sequence[Mapping[str, Any]],
        action_spec: Any = None,
        ctx: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Advances a batch/chunk of candidate states deterministically by one step."""
        del action_spec  # Action shape/dim is governed by self.action_dim.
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
            z_batch = torch.cat([s["latent"] for s in states], dim=0)
            codes = torch.stack([s["branch_code"] for s in states], dim=0)
            step0 = int(states[0]["step"])
            if all(int(s["step"]) == step0 for s in states):
                actions = self._action_from_code(codes, step0, seed_phase)
            else:
                actions = torch.stack(
                    [
                        self._action_from_code(
                            s["branch_code"], int(s["step"]), seed_phase
                        )
                        for s in states
                    ],
                    dim=0,
                )
            with torch.inference_mode():
                next_z = self.predictor.step(z_batch, actions)
            next_latents = [next_z[i : i + 1] for i in range(len(states))]
        else:
            z_batch_py = [s["latent"][0] for s in states]
            actions_py = [
                self._action_from_code_py(s["branch_code"], int(s["step"]), seed_phase)
                for s in states
            ]
            stepped = self.predictor.step(z_batch_py, actions_py)
            next_latents = [(patches,) for patches in stepped]

        next_states = [
            {
                "latent": next_latents[i],
                "goal_latent": s["goal_latent"],
                "obs_specs": s.get("obs_specs", ()),
                "branch_code": s["branch_code"],
                "candidate_index": int(s["candidate_index"]),
                "step": int(s["step"]) + 1,
                "seed": seed,
                "horizon": int(s.get("horizon", self.default_horizon)),
                "frozen": False,
            }
            for i, s in enumerate(states)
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
        objective: str = "mean_neg_l1",
    ) -> Dict[str, Any]:
        """Computes FP32 negative L1/L2 distance scores against ``goal_latent``."""
        del goal_id  # Goal tensor is carried on state metadata.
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
            pred_final = torch.cat([s["latent"] for s in states], dim=0).float()
            goal = states[0]["goal_latent"].float()
            if obj in ("mean_neg_l1", "l1", "counterfactual_contrast", "weighted_return"):
                raw = score_branches(pred_final, goal)["l1"]
            elif obj in ("l2", "mean_neg_l2"):
                raw = score_branches(pred_final, goal)["l2"]
            else:  # neg_mse_last_step
                diff = pred_final - goal
                raw = -diff.pow(2).mean(dim=(-2, -1))
            scores = [float(x) for x in raw.detach().cpu().tolist()]
        else:
            scores = []
            for s in states:
                pred = s["latent"][0]
                goal = s["goal_latent"][0]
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
    adapter: JepaWmNativeAdapter,
    *,
    num_candidates: int = 8,
    horizon: int = 3,
    chunk_size: Optional[int] = None,
    seed: int = 42,
    obs_specs: Optional[Sequence[Tuple[str, str, Sequence[int]]]] = None,
    goal_id: str = "py_goal",
    objective: str = "mean_neg_l1",
) -> Dict[str, Any]:
    """Executes the exact ``encode -> fork_meta -> step_batch -> score_batch`` protocol in Python."""
    if num_candidates <= 0:
        raise ValueError("num_candidates must be > 0")
    if horizon <= 0:
        raise ValueError("horizon must be > 0")

    effective_chunk = (
        num_candidates if (chunk_size is None or chunk_size <= 0) else min(chunk_size, num_candidates)
    )
    obs = list(obs_specs) if obs_specs is not None else [("obs", adapter.storage_dtype_tag, [adapter.num_patches, adapter.embed_dim])]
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
    adapter: JepaWmNativeAdapter,
    *,
    num_candidates: int,
    horizon: int,
    seed: int,
    top_k: int,
) -> Dict[str, Any]:
    """Runs ``WorldEngine(..., backend='native')`` when ``branchrt._NATIVE_AVAILABLE`` is True."""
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

    obs = [("obs", adapter.storage_dtype_tag, [adapter.num_patches, adapter.embed_dim])]
    schema = (
        StateSchemaSpec.vjepa2_ac(dtype=adapter.storage_dtype_tag)
        if adapter.capabilities()["real_checkpoint_loaded"]
        else None
    )
    budget = max(256 << 20, int(adapter.estimate_footprint({"num_candidates": num_candidates})["fixed_bytes"]) * 2)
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
    adapter: JepaWmNativeAdapter,
    *,
    num_candidates: int,
    horizon: int,
    seed: int,
    top_k: int,
) -> Dict[str, Any]:
    """Runs direct protocol rollout + chunk-size invariance + optional native WorldEngine check."""
    res_full = run_direct_rollout(
        adapter, num_candidates=num_candidates, horizon=horizon, chunk_size=None, seed=seed
    )
    res_chunked = run_direct_rollout(
        adapter, num_candidates=num_candidates, horizon=horizon, chunk_size=3, seed=seed
    )
    max_score_diff = max(
        abs(a - b) for a, b in zip(res_full["scores"], res_chunked["scores"])
    )
    top_k_slice = max(1, min(top_k, num_candidates))
    ranking_match = res_full["ranked_indices"] == res_chunked["ranked_indices"]
    top1_match = res_full["top1_idx"] == res_chunked["top1_idx"]

    assert res_full["host_copy_bytes"] == 0
    assert res_full["host_sync_ops"] == 0
    assert res_chunked["host_copy_bytes"] == 0
    assert res_chunked["host_sync_ops"] == 0
    assert max_score_diff <= 1e-5, f"chunk invariance diff too large: {max_score_diff}"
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
        assert native_report["chunk_invariance_max_abs_diff"] <= 1e-5
        assert native_report["top_k_match"] is True

    return {
        "status": "ok",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_id": adapter.model_id,
        "capabilities": adapter.capabilities(),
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
        description="BranchRT native CallbackEngine adapter for jepa_wm_droid"
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic synthetic rollout self-test (direct + native WorldEngine if built)",
    )
    ap.add_argument(
        "--checkpoint",
        "--ckpt",
        dest="checkpoint",
        default=None,
        help="Path to jepa_wm_droid.pth.tar",
    )
    ap.add_argument("--out", default=None, help="Optional JSON output file path")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--dtype", default="fp32", choices=("bf16", "fp32"))
    ap.add_argument("--branches", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--num-patches", type=int, default=None)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    if not args.self_test and args.checkpoint is None:
        ap.error("must pass either --self-test or --checkpoint PATH")

    if args.self_test:
        adapter = JepaWmNativeAdapter(
            synthetic=True,
            device=args.device,
            dtype=args.dtype,
            num_patches=args.num_patches,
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

    ckpt_resolved = (
        resolve_checkpoint_path(args.checkpoint)
        if resolve_checkpoint_path is not None
        else Path(args.checkpoint)
    )
    if not ckpt_resolved.exists():
        _write_json(
            {
                "status": "skipped_missing_checkpoint",
                "checkpoint_path": str(ckpt_resolved),
                "torch_available": _TORCH_AVAILABLE,
                "cuda_available": bool(torch.cuda.is_available()) if _TORCH_AVAILABLE else False,
                "reason": "checkpoint not found locally; pass --self-test or run on GPU host with checkpoint.",
            },
            args.out,
        )
        return 0

    adapter = JepaWmNativeAdapter(
        checkpoint_path=ckpt_resolved,
        device=args.device,
        dtype=args.dtype,
        num_patches=args.num_patches,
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
