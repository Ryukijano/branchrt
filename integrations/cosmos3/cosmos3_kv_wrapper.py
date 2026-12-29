#!/usr/bin/env python3
"""Cosmos3 multi-branch KV wrapper and state snapshot primitives.

Implements Stage 1C snapshot/isolation primitives documented in
``COSMOS3_SNAPSHOT_SPEC.md``:
  1. ``Cosmos3UndKvCache`` — immutable, read-only encode-once UND KV cache
     (``[T_und, H_kv, head_dim]`` BF16 per layer, ``144 KiB/token`` across 36
     Cosmos3-Nano layers) shared across ``B`` GEN branches with zero copy.
  2. ``Cosmos3BranchSnapshot`` + ``snapshot_vae_feat_map`` /
     ``restore_vae_feat_map`` + ``snapshot_unipc`` / ``restore_unipc`` +
     ``snapshot_cuda_rng`` / ``restore_cuda_rng`` — isolated per-branch mutable
     snapshots, strictly preserving ``AutoencoderKLWan`` ``"Rep"`` vs ``None``
     sentinels and deep-cloning tensor slots so branches never alias.
  3. ``Cosmos3CachedUndAttnProcessor`` & ``patch_cosmos3_und_kv`` — wraps
     ``diffusers``'s ``Cosmos3AttnProcessor`` when available, or operates on
     pure-PyTorch mock two-way attention modules on CPU-only hosts.
  4. Real-checkpoint probe entrypoint (``--checkpoint``, ``Cosmos3-Edge-Policy-DROID``,
     or 1-layer ``Cosmos3-Nano`` fallback) gated by ``MemAvailable >= 25 GiB``.
"""
from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

COSMOS3_NANO_LAYERS = 36
COSMOS3_NANO_KV_HEADS = 8
COSMOS3_NANO_HEAD_DIM = 128
COSMOS3_NANO_BYTES_PER_TOKEN = COSMOS3_NANO_LAYERS * 2 * COSMOS3_NANO_KV_HEADS * COSMOS3_NANO_HEAD_DIM * 2  # 147,456 B = 144 KiB

MIN_MEM_AVAILABLE_GIB = 25.0
VALID_CFG_MODES = ("cond", "uncond", "single")


def has_diffusers() -> bool:
    """Returns True when ``diffusers`` and Cosmos3 attention classes are importable."""
    if importlib.util.find_spec("diffusers") is None:
        return False
    try:
        from diffusers.models.transformers.transformer_cosmos3 import (  # noqa: F401
            Cosmos3AttnProcessor,
            Cosmos3OmniTransformer,
        )

        return True
    except Exception:
        return False


def package_version(dist_name: str) -> Optional[str]:
    """Returns an installed distribution version without failing when absent."""
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def module_origin(module_name: str) -> Optional[str]:
    """Returns the import origin for a module without importing it."""
    spec = importlib.util.find_spec(module_name)
    return None if spec is None else spec.origin


def runtime_environment_report() -> Dict[str, Optional[str]]:
    """Captures package versions/origins needed to interpret checkpoint probes."""
    return {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "diffusers_version": package_version("diffusers"),
        "diffusers_origin": module_origin("diffusers"),
        "transformers_version": package_version("transformers"),
        "huggingface_hub_version": package_version("huggingface-hub"),
    }


def get_mem_available_gib() -> float:
    """Returns host MemAvailable in GiB on Linux, or -1.0 when unavailable."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 ** 2)
    except OSError:
        pass
    return -1.0


def _dtype_elem_bytes(dtype: torch.dtype) -> int:
    return int(torch.empty((), dtype=dtype).element_size())


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Applies RoPE over ``[..., seq, heads, head_dim]`` with ``cos/sin`` ``[..., seq, 1, head_dim]``."""
    return x * cos + _rotate_half(x) * sin


def compute_1d_rope_fp32(
    positions: torch.Tensor,
    head_dim: int,
    *,
    rope_theta: float = 5_000_000.0,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes RoPE cos/sin strictly in FP32 before casting to ``out_dtype``.

    Matches ``Cosmos3VLTextRotaryEmbedding`` precision requirement: BF16 loses
    integer precision past 256, causing adjacent positions to collide.
    """
    pos_f32 = positions.to(dtype=torch.float32)
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim)
    )
    freqs = torch.outer(pos_f32.reshape(-1), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(out_dtype), emb.sin().to(out_dtype)


@dataclass(frozen=True)
class Cosmos3UndKvCache:
    """Immutable, shareable encode-once UND KV cache across ``L`` layers.

    Each layer holds ``(k_und, v_und)`` with shape ``[T_und, H_kv, head_dim]``.
    """

    layers: Tuple[Tuple[torch.Tensor, torch.Tensor], ...]
    und_len: int
    cfg_mode: str = "cond"
    num_key_value_heads: int = COSMOS3_NANO_KV_HEADS
    head_dim: int = COSMOS3_NANO_HEAD_DIM
    dtype: torch.dtype = torch.bfloat16
    read_only: bool = True

    def __post_init__(self) -> None:
        if self.cfg_mode not in VALID_CFG_MODES:
            raise ValueError(f"invalid cfg_mode {self.cfg_mode!r}; expected {VALID_CFG_MODES}")
        if self.und_len < 0:
            raise ValueError(f"und_len must be >= 0, got {self.und_len}")
        if not self.layers:
            raise ValueError("Cosmos3UndKvCache requires at least one layer")
        if not self.read_only:
            raise ValueError("Cosmos3UndKvCache must remain read_only=True")
        frozen_layers: List[Tuple[torch.Tensor, torch.Tensor]] = []
        expected_shape = (self.und_len, self.num_key_value_heads, self.head_dim)
        for idx, (k, v) in enumerate(self.layers):
            if tuple(k.shape) != expected_shape or tuple(v.shape) != expected_shape:
                raise ValueError(
                    f"layer {idx} shape mismatch: expected {expected_shape}, "
                    f"got k={tuple(k.shape)}, v={tuple(v.shape)}"
                )
            if k.dtype != self.dtype or v.dtype != self.dtype:
                raise ValueError(
                    f"layer {idx} dtype mismatch: expected {self.dtype}, "
                    f"got k={k.dtype}, v={v.dtype}"
                )
            k_ro = k.detach().contiguous()
            v_ro = v.detach().contiguous()
            k_ro.requires_grad_(False)
            v_ro.requires_grad_(False)
            frozen_layers.append((k_ro, v_ro))
        object.__setattr__(self, "layers", tuple(frozen_layers))

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @classmethod
    def expected_bytes_per_token(
        cls,
        *,
        num_layers: int = COSMOS3_NANO_LAYERS,
        num_key_value_heads: int = COSMOS3_NANO_KV_HEADS,
        head_dim: int = COSMOS3_NANO_HEAD_DIM,
        dtype: torch.dtype = torch.bfloat16,
    ) -> int:
        """Exact K+V bytes per token across all layers (147,456 B = 144 KiB for 36L Nano)."""
        return num_layers * 2 * num_key_value_heads * head_dim * _dtype_elem_bytes(dtype)

    @classmethod
    def from_layer_kv(
        cls,
        kv_pairs: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        *,
        cfg_mode: str = "cond",
    ) -> "Cosmos3UndKvCache":
        if not kv_pairs:
            raise ValueError("kv_pairs must not be empty")
        k0 = kv_pairs[0][0]
        if k0.ndim != 3:
            raise ValueError(f"expected [T_und, H_kv, head_dim], got {tuple(k0.shape)}")
        t_und, h_kv, dh = k0.shape
        return cls(
            layers=tuple((k.detach().clone(), v.detach().clone()) for k, v in kv_pairs),
            und_len=int(t_und),
            cfg_mode=cfg_mode,
            num_key_value_heads=int(h_kv),
            head_dim=int(dh),
            dtype=k0.dtype,
            read_only=True,
        )

    @classmethod
    def allocate_zeros(
        cls,
        und_len: int,
        *,
        num_layers: int = COSMOS3_NANO_LAYERS,
        num_key_value_heads: int = COSMOS3_NANO_KV_HEADS,
        head_dim: int = COSMOS3_NANO_HEAD_DIM,
        dtype: torch.dtype = torch.bfloat16,
        cfg_mode: str = "cond",
        device: torch.device | str = "cpu",
    ) -> "Cosmos3UndKvCache":
        layers = tuple(
            (
                torch.zeros(und_len, num_key_value_heads, head_dim, dtype=dtype, device=device),
                torch.zeros(und_len, num_key_value_heads, head_dim, dtype=dtype, device=device),
            )
            for _ in range(num_layers)
        )
        return cls(
            layers=layers,
            und_len=und_len,
            cfg_mode=cfg_mode,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            dtype=dtype,
            read_only=True,
        )

    def layer(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.layers[layer_idx]

    def bytes_per_token_per_layer(self) -> int:
        return 2 * self.num_key_value_heads * self.head_dim * _dtype_elem_bytes(self.dtype)

    def bytes_per_token(self) -> int:
        return self.num_layers * self.bytes_per_token_per_layer()

    def actual_bytes(self) -> int:
        return sum(
            int(k.numel() * k.element_size() + v.numel() * v.element_size())
            for k, v in self.layers
        )

    def fingerprint(self) -> str:
        """Computes SHA-256 over all cached K/V buffers to verify immutability."""
        h = hashlib.sha256()
        for k, v in self.layers:
            for t in (k, v):
                arr = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
                h.update(arr)
        return h.hexdigest()


# ---------------------------------------------------------------------------
# AutoencoderKLWan causal-conv cache snapshot/restore (preserves "Rep" vs None)
# ---------------------------------------------------------------------------

def snapshot_vae_feat_map(
    feat_map: Sequence[None | str | torch.Tensor],
) -> List[None | str | torch.Tensor]:
    """Snapshots ``AutoencoderKLWan`` ``_enc_feat_map`` / ``_feat_map``.

    Strictly preserves string sentinels (notably ``"Rep"`` on chunk 0) and
    ``None`` slots, while deep-cloning tensor entries with ``requires_grad=False``.
    """
    out: List[None | str | torch.Tensor] = []
    for idx, slot in enumerate(feat_map):
        if slot is None:
            out.append(None)
        elif isinstance(slot, str):
            out.append(slot)
        elif isinstance(slot, torch.Tensor):
            cloned = slot.detach().clone()
            cloned.requires_grad_(False)
            out.append(cloned)
        else:
            raise TypeError(
                f"unexpected VAE cache slot type at index {idx}: {type(slot).__name__}; "
                "expected None, str ('Rep'), or torch.Tensor"
            )
    return out


def restore_vae_feat_map(
    snap: Sequence[None | str | torch.Tensor],
) -> List[None | str | torch.Tensor]:
    """Restores an independent clone of a VAE cache snapshot for a branch."""
    return snapshot_vae_feat_map(snap)


def vae_feat_map_bytes(feat_map: Optional[Sequence[None | str | torch.Tensor]]) -> int:
    if not feat_map:
        return 0
    return sum(
        int(slot.numel() * slot.element_size())
        for slot in feat_map
        if isinstance(slot, torch.Tensor)
    )


# ---------------------------------------------------------------------------
# UniPCMultistepScheduler snapshot / restore
# ---------------------------------------------------------------------------

def _clone_sched_item(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, torch.Tensor):
        c = val.detach().clone()
        c.requires_grad_(False)
        return c
    return copy.deepcopy(val)


def snapshot_unipc(sched: Any) -> Dict[str, Any]:
    """Captures mutable multistep state of ``UniPCMultistepScheduler`` (or mock)."""
    timesteps = getattr(sched, "timesteps", None)
    sigmas = getattr(sched, "sigmas", None)
    return {
        "model_outputs": [_clone_sched_item(x) for x in sched.model_outputs],
        "timestep_list": [_clone_sched_item(x) for x in sched.timestep_list],
        "last_sample": _clone_sched_item(sched.last_sample),
        "lower_order_nums": int(sched.lower_order_nums),
        "this_order": getattr(sched, "this_order", None),
        "_step_index": sched._step_index,
        "_begin_index": getattr(sched, "_begin_index", None),
        "num_inference_steps": getattr(sched, "num_inference_steps", None),
        "timesteps": _clone_sched_item(timesteps),
        "sigmas": _clone_sched_item(sigmas),
    }


def restore_unipc(sched: Any, snap: Mapping[str, Any]) -> None:
    """Restores a cloned ``UniPCMultistepScheduler`` state onto ``sched``."""
    sched.model_outputs = [_clone_sched_item(x) for x in snap["model_outputs"]]
    sched.timestep_list = [_clone_sched_item(x) for x in snap["timestep_list"]]
    sched.last_sample = _clone_sched_item(snap["last_sample"])
    sched.lower_order_nums = int(snap["lower_order_nums"])
    if snap.get("this_order") is not None or hasattr(sched, "this_order"):
        sched.this_order = snap.get("this_order")
    sched._step_index = snap["_step_index"]
    if hasattr(sched, "_begin_index") or snap.get("_begin_index") is not None:
        sched._begin_index = snap.get("_begin_index")
    if hasattr(sched, "num_inference_steps") or snap.get("num_inference_steps") is not None:
        sched.num_inference_steps = snap.get("num_inference_steps")
    if snap.get("timesteps") is not None or hasattr(sched, "timesteps"):
        sched.timesteps = _clone_sched_item(snap.get("timesteps"))
    if snap.get("sigmas") is not None or hasattr(sched, "sigmas"):
        sched.sigmas = _clone_sched_item(snap.get("sigmas"))


def unipc_state_bytes(snap: Mapping[str, Any]) -> int:
    total = 0
    for x in snap.get("model_outputs", ()):
        if isinstance(x, torch.Tensor):
            total += x.numel() * x.element_size()
    if isinstance(snap.get("last_sample"), torch.Tensor):
        ls = snap["last_sample"]
        total += ls.numel() * ls.element_size()
    for x in snap.get("timestep_list", ()):
        if isinstance(x, torch.Tensor):
            total += x.numel() * x.element_size()
        elif x is not None:
            total += 8
    for key in ("timesteps", "sigmas"):
        t = snap.get(key)
        if isinstance(t, torch.Tensor):
            total += t.numel() * t.element_size()
    total += 32  # scalar counters/indices
    return int(total)


# ---------------------------------------------------------------------------
# CUDA / CPU Philox RNG state snapshot / restore
# ---------------------------------------------------------------------------

def _is_cuda_device(device: torch.device | str | int | None) -> bool:
    if device is None:
        return torch.cuda.is_available()
    if isinstance(device, int):
        return True
    dev = torch.device(device)
    return dev.type == "cuda"


def snapshot_cuda_rng(
    device: torch.device | str | int | None = None,
    *,
    allow_cpu_fallback: bool = False,
) -> torch.Tensor:
    """Snapshots CUDA Philox RNG state (or CPU RNG state when explicitly requested)."""
    if _is_cuda_device(device):
        if not torch.cuda.is_available():
            if not allow_cpu_fallback:
                raise RuntimeError("snapshot_cuda_rng requested CUDA RNG state, but CUDA is unavailable")
            return torch.get_rng_state().clone()
        idx = 0 if device is None else (device if isinstance(device, int) else (torch.device(device).index or 0))
        return torch.cuda.get_rng_state(device=idx).clone()
    return torch.get_rng_state().clone()


def restore_cuda_rng(
    state: torch.Tensor,
    device: torch.device | str | int | None = None,
    *,
    allow_cpu_fallback: bool = False,
) -> None:
    """Restores CUDA Philox RNG state (or CPU RNG state when explicitly requested)."""
    if _is_cuda_device(device):
        if not torch.cuda.is_available():
            if not allow_cpu_fallback:
                raise RuntimeError("restore_cuda_rng requested CUDA RNG state, but CUDA is unavailable")
            torch.set_rng_state(state.clone())
            return
        idx = 0 if device is None else (device if isinstance(device, int) else (torch.device(device).index or 0))
        torch.cuda.set_rng_state(state.clone(), device=idx)
        return
    torch.set_rng_state(state.clone())


# ---------------------------------------------------------------------------
# Complete per-branch snapshot container
# ---------------------------------------------------------------------------

@dataclass
class Cosmos3BranchSnapshot:
    """Complete multi-component branch state at a chunk or mid-denoise fork.

    ``und_kv`` is immutable and shared by reference across all forked siblings;
    all mutable components are deep-cloned per branch.
    """

    und_kv: Cosmos3UndKvCache | Dict[str, Cosmos3UndKvCache]
    active_noisy_chunk: Dict[str, torch.Tensor] = field(default_factory=dict)
    rng_state: Optional[torch.Tensor] = None
    rng_backend: str = "cpu"
    schedulers: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    vae_enc_feat_map: Optional[List[None | str | torch.Tensor]] = None
    vae_dec_feat_map: Optional[List[None | str | torch.Tensor]] = None
    gen_clean_kv: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None
    mrope_state: Dict[str, Any] = field(default_factory=dict)
    conditioning_state: Dict[str, Any] = field(default_factory=dict)
    branch_id: str = "root"
    parent_id: Optional[str] = None

    def fork(
        self,
        count: int,
        branch_ids: Optional[Sequence[str]] = None,
    ) -> List["Cosmos3BranchSnapshot"]:
        """Forks ``count`` isolated sibling snapshots sharing ``und_kv``."""
        if count <= 0:
            raise ValueError(f"count must be > 0, got {count}")
        if branch_ids is not None and len(branch_ids) != count:
            raise ValueError("len(branch_ids) must equal count")
        forks: List[Cosmos3BranchSnapshot] = []
        for idx in range(count):
            bid = branch_ids[idx] if branch_ids is not None else f"{self.branch_id}/b{idx}"
            forks.append(
                Cosmos3BranchSnapshot(
                    und_kv=self.und_kv,  # read-only shared reference
                    active_noisy_chunk={
                        k: v.detach().clone() for k, v in self.active_noisy_chunk.items()
                    },
                    rng_state=None if self.rng_state is None else self.rng_state.detach().clone(),
                    rng_backend=self.rng_backend,
                    schedulers={
                        name: {
                            "model_outputs": [_clone_sched_item(x) for x in s["model_outputs"]],
                            "timestep_list": [_clone_sched_item(x) for x in s["timestep_list"]],
                            "last_sample": _clone_sched_item(s["last_sample"]),
                            "lower_order_nums": int(s["lower_order_nums"]),
                            "this_order": s.get("this_order"),
                            "_step_index": s["_step_index"],
                            "_begin_index": s.get("_begin_index"),
                            "num_inference_steps": s.get("num_inference_steps"),
                            "timesteps": _clone_sched_item(s.get("timesteps")),
                            "sigmas": _clone_sched_item(s.get("sigmas")),
                        }
                        for name, s in self.schedulers.items()
                    },
                    vae_enc_feat_map=(
                        None
                        if self.vae_enc_feat_map is None
                        else restore_vae_feat_map(self.vae_enc_feat_map)
                    ),
                    vae_dec_feat_map=(
                        None
                        if self.vae_dec_feat_map is None
                        else restore_vae_feat_map(self.vae_dec_feat_map)
                    ),
                    gen_clean_kv=(
                        None
                        if self.gen_clean_kv is None
                        else tuple((k.detach().clone(), v.detach().clone()) for k, v in self.gen_clean_kv)
                    ),
                    mrope_state=copy.deepcopy(self.mrope_state),
                    conditioning_state=copy.deepcopy(self.conditioning_state),
                    branch_id=bid,
                    parent_id=self.branch_id,
                )
            )
        return forks

    def byte_breakdown(self) -> Dict[str, int]:
        if isinstance(self.und_kv, Cosmos3UndKvCache):
            und_bytes = self.und_kv.actual_bytes()
        else:
            und_bytes = sum(cache.actual_bytes() for cache in self.und_kv.values())

        noisy_bytes = sum(
            int(t.numel() * t.element_size()) for t in self.active_noisy_chunk.values()
        )
        sched_bytes = sum(unipc_state_bytes(s) for s in self.schedulers.values())
        rng_bytes = 0 if self.rng_state is None else int(self.rng_state.numel() * self.rng_state.element_size())
        vae_enc_bytes = vae_feat_map_bytes(self.vae_enc_feat_map)
        vae_dec_bytes = vae_feat_map_bytes(self.vae_dec_feat_map)
        gen_clean_bytes = (
            0
            if self.gen_clean_kv is None
            else sum(int(k.numel() * k.element_size() + v.numel() * v.element_size()) for k, v in self.gen_clean_kv)
        )
        per_branch = noisy_bytes + sched_bytes + rng_bytes + vae_enc_bytes + vae_dec_bytes + gen_clean_bytes
        return {
            "shared_und_kv_bytes": und_bytes,
            "per_branch_active_noisy_bytes": noisy_bytes,
            "per_branch_scheduler_bytes": sched_bytes,
            "per_branch_rng_bytes": rng_bytes,
            "per_branch_vae_enc_bytes": vae_enc_bytes,
            "per_branch_vae_dec_bytes": vae_dec_bytes,
            "per_branch_gen_clean_kv_bytes": gen_clean_bytes,
            "per_branch_total_bytes": per_branch,
        }


# ---------------------------------------------------------------------------
# Cosmos3 two-way attention wrapper (diffusers Cosmos3AttnProcessor + CPU mock)
# ---------------------------------------------------------------------------

class Cosmos3UndKvStore:
    """Mutable builder / read-only handle holding per-layer UND KV caches."""

    def __init__(self, *, num_layers: int, cfg_mode: str = "cond") -> None:
        self.num_layers = num_layers
        self.cfg_mode = cfg_mode
        self._layers: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._frozen_cache: Optional[Cosmos3UndKvCache] = None

    def record(self, layer_idx: int, k_und: torch.Tensor, v_und: torch.Tensor) -> None:
        if self._frozen_cache is not None:
            raise RuntimeError("Cosmos3UndKvStore is already frozen; cannot overwrite layer KV")
        # Expect [T_und, H_kv, head_dim]
        if k_und.ndim == 4:
            if k_und.shape[0] != 1:
                raise ValueError(f"expected batch=1 for UND KV capture, got {tuple(k_und.shape)}")
            k_und = k_und[0]
            v_und = v_und[0]
        self._layers[layer_idx] = (k_und.detach().clone(), v_und.detach().clone())

    def get(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._frozen_cache is not None:
            return self._frozen_cache.layer(layer_idx)
        return self._layers[layer_idx]

    def finalize(self) -> Cosmos3UndKvCache:
        if self._frozen_cache is not None:
            return self._frozen_cache
        missing = [i for i in range(self.num_layers) if i not in self._layers]
        if missing:
            raise ValueError(f"missing UND KV layers before finalize: {missing}")
        ordered = [self._layers[i] for i in range(self.num_layers)]
        self._frozen_cache = Cosmos3UndKvCache.from_layer_kv(ordered, cfg_mode=self.cfg_mode)
        self._layers.clear()
        return self._frozen_cache


class Cosmos3CachedUndAttnProcessor:
    """Wraps ``diffusers``'s ``Cosmos3AttnProcessor`` (or CPU mock attn) to cache UND KV.

    Supports three explicit modes:
      - ``"passthrough"``: delegates to ``base_processor`` (when available) or runs
        two-way causal-UND + bidirectional-GEN attention without caching.
      - ``"capture_und"``: computes causal UND self-attention once, stores immutable
        post-norm/post-RoPE ``(k_und, v_und)`` into ``kv_store`` for ``layer_idx``,
        and computes GEN attention over ``cat([k_und, k_gen])``.
      - ``"reuse_und"``: skips UND projections completely, reads immutable
        ``(k_und, v_und)`` from ``kv_cache`` / ``kv_store``, and runs batched ``B``
        GEN branches over ``cat([k_und_expanded, k_gen])``.
    """

    def __init__(
        self,
        *,
        layer_idx: int = 0,
        base_processor: Any = None,
        kv_store: Optional[Cosmos3UndKvStore] = None,
        kv_cache: Optional[Cosmos3UndKvCache] = None,
        mode: str = "passthrough",
    ) -> None:
        self.layer_idx = layer_idx
        self.base_processor = base_processor
        self.kv_store = kv_store
        self.kv_cache = kv_cache
        self.mode = mode

    def _get_cached_kv(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.kv_cache is not None:
            return self.kv_cache.layer(self.layer_idx)
        if self.kv_store is not None:
            return self.kv_store.get(self.layer_idx)
        raise RuntimeError(f"layer {self.layer_idx}: no kv_cache or kv_store configured for reuse_und")

    @staticmethod
    def _project_und_kv_and_out(
        attn: Any,
        und_hidden: torch.Tensor,
        cos_und: torch.Tensor,
        sin_und: torch.Tensor,
        *,
        compute_out: bool = True,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        # Accept [T_und, D] or [1, T_und, D]
        squeeze_batch = und_hidden.ndim == 2
        u = und_hidden.unsqueeze(0) if squeeze_batch else und_hidden
        bsz, t_und, _ = u.shape
        if bsz != 1:
            raise ValueError(f"UND encoding expects batch=1, got {bsz}")

        h_q = int(attn.num_attention_heads)
        h_kv = int(attn.num_key_value_heads)
        dh = int(attn.head_dim)

        k_u = attn.norm_k(attn.to_k(u).view(bsz, t_und, h_kv, dh))
        v_u = attn.to_v(u).view(bsz, t_und, h_kv, dh)

        cos_b = cos_und.view(1, t_und, 1, dh)
        sin_b = sin_und.view(1, t_und, 1, dh)
        k_u = apply_rotary_pos_emb(k_u, cos_b, sin_b)

        out_u: Optional[torch.Tensor] = None
        if compute_out:
            q_u = attn.norm_q(attn.to_q(u).view(bsz, t_und, h_q, dh))
            q_u = apply_rotary_pos_emb(q_u, cos_b, sin_b)
            attn_out = F.scaled_dot_product_attention(
                q_u.transpose(1, 2),
                k_u.transpose(1, 2),
                v_u.transpose(1, 2),
                is_causal=True,
                enable_gqa=(h_q != h_kv),
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, t_und, h_q * dh)
            out_u = attn.to_out[0](attn_out) if isinstance(attn.to_out, nn.ModuleList) else attn.to_out(attn_out)
            if squeeze_batch:
                out_u = out_u.squeeze(0)

        return out_u, k_u.squeeze(0), v_u.squeeze(0)

    @staticmethod
    def _attend_gen_with_und_kv(
        attn: Any,
        gen_hidden: torch.Tensor,
        k_und: torch.Tensor,
        v_und: torch.Tensor,
        cos_gen: torch.Tensor,
        sin_gen: torch.Tensor,
        *,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        squeeze_batch = gen_hidden.ndim == 2
        g = gen_hidden.unsqueeze(0) if squeeze_batch else gen_hidden
        bsz, t_gen, _ = g.shape

        h_q = int(attn.num_attention_heads)
        h_kv = int(attn.num_key_value_heads)
        dh = int(attn.head_dim)

        q_g = attn.norm_added_q(attn.add_q_proj(g).view(bsz, t_gen, h_q, dh))
        k_g = attn.norm_added_k(attn.add_k_proj(g).view(bsz, t_gen, h_kv, dh))
        v_g = attn.add_v_proj(g).view(bsz, t_gen, h_kv, dh)

        cos_b = cos_gen.view(1, t_gen, 1, dh)
        sin_b = sin_gen.view(1, t_gen, 1, dh)
        q_g = apply_rotary_pos_emb(q_g, cos_b, sin_b)
        k_g = apply_rotary_pos_emb(k_g, cos_b, sin_b)

        # k_und / v_und shape: [T_und, H_kv, dh] -> expand zero-copy to [B, H_kv, T_und, dh]
        k_und_b = k_und.unsqueeze(0).transpose(1, 2).expand(bsz, -1, -1, -1)
        v_und_b = v_und.unsqueeze(0).transpose(1, 2).expand(bsz, -1, -1, -1)

        k_all = torch.cat([k_und_b, k_g.transpose(1, 2)], dim=2)
        v_all = torch.cat([v_und_b, v_g.transpose(1, 2)], dim=2)

        out = F.scaled_dot_product_attention(
            q_g.transpose(1, 2),
            k_all,
            v_all,
            attn_mask=attn_mask,
            is_causal=False,
            enable_gqa=(h_q != h_kv),
        )
        out = out.transpose(1, 2).contiguous().view(bsz, t_gen, h_q * dh)
        out = attn.to_add_out(out)
        return out.squeeze(0) if squeeze_batch else out

    def forward_two_way(
        self,
        attn: Any,
        *,
        und_hidden: Optional[torch.Tensor],
        gen_hidden: torch.Tensor,
        cos_und: Optional[torch.Tensor] = None,
        sin_und: Optional[torch.Tensor] = None,
        cos_gen: torch.Tensor,
        sin_gen: torch.Tensor,
        gen_attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """Executes Cosmos3 two-way attention in ``passthrough``, ``capture_und``, or ``reuse_und``."""
        if self.mode == "reuse_und":
            k_und, v_und = self._get_cached_kv()
            gen_out = self._attend_gen_with_und_kv(
                attn, gen_hidden, k_und, v_und, cos_gen, sin_gen, attn_mask=gen_attn_mask
            )
            return None, gen_out

        if und_hidden is None or cos_und is None or sin_und is None:
            raise ValueError(f"mode={self.mode!r} requires und_hidden, cos_und, and sin_und")

        und_out, k_und, v_und = self._project_und_kv_and_out(
            attn, und_hidden, cos_und, sin_und, compute_out=True
        )
        if self.mode == "capture_und" and self.kv_store is not None:
            self.kv_store.record(self.layer_idx, k_und, v_und)

        gen_out = self._attend_gen_with_und_kv(
            attn, gen_hidden, k_und, v_und, cos_gen, sin_gen, attn_mask=gen_attn_mask
        )
        return und_out, gen_out

    def __call__(self, attn: Any, *args: Any, **kwargs: Any) -> Any:
        """Diffusers-compatible processor hook delegating when wrapped."""
        if self.mode == "passthrough" and self.base_processor is not None:
            return self.base_processor(attn, *args, **kwargs)

        # Support direct pure-PyTorch mock invocation with explicit keyword arguments.
        if "gen_hidden" in kwargs and "cos_gen" in kwargs and "sin_gen" in kwargs:
            return self.forward_two_way(attn, **kwargs)

        if self.base_processor is not None:
            # When wrapping diffusers' Cosmos3AttnProcessor inside a full forward pass,
            # preserve exact upstream behavior on passthrough/capture and expose
            # forward_two_way() for branched GEN-only rollouts.
            return self.base_processor(attn, *args, **kwargs)

        raise TypeError(
            "Cosmos3CachedUndAttnProcessor called without base_processor or explicit "
            "forward_two_way keyword arguments."
        )


@dataclass
class Cosmos3PatchHandle:
    """Restores original ``self_attn.processor`` objects on unpatch()."""

    model: Any
    kv_store: Cosmos3UndKvStore
    processors: List[Cosmos3CachedUndAttnProcessor]
    _originals: List[Tuple[Any, Any]]

    def set_mode(self, mode: str, kv_cache: Optional[Cosmos3UndKvCache] = None) -> None:
        for proc in self.processors:
            proc.mode = mode
            if kv_cache is not None:
                proc.kv_cache = kv_cache

    def unpatch(self) -> None:
        for attn_mod, orig in self._originals:
            if hasattr(attn_mod, "set_processor"):
                attn_mod.set_processor(orig)
            else:
                attn_mod.processor = orig


def patch_cosmos3_und_kv(
    model: Any,
    *,
    cfg_mode: str = "cond",
    mode: str = "capture_und",
) -> Cosmos3PatchHandle:
    """Wraps every layer's ``self_attn.processor`` with ``Cosmos3CachedUndAttnProcessor``."""
    if not hasattr(model, "layers"):
        raise AttributeError("model must expose .layers (Cosmos3OmniTransformer or mock)")
    layers = list(model.layers)
    kv_store = Cosmos3UndKvStore(num_layers=len(layers), cfg_mode=cfg_mode)
    processors: List[Cosmos3CachedUndAttnProcessor] = []
    originals: List[Tuple[Any, Any]] = []

    for idx, layer in enumerate(layers):
        attn = layer.self_attn
        orig_proc = getattr(attn, "processor", None)
        wrapped = Cosmos3CachedUndAttnProcessor(
            layer_idx=idx,
            base_processor=orig_proc,
            kv_store=kv_store,
            mode=mode,
        )
        originals.append((attn, orig_proc))
        processors.append(wrapped)
        if hasattr(attn, "set_processor"):
            attn.set_processor(wrapped)
        else:
            attn.processor = wrapped

    return Cosmos3PatchHandle(
        model=model,
        kv_store=kv_store,
        processors=processors,
        _originals=originals,
    )


# ---------------------------------------------------------------------------
# Lightweight CPU mock two-way attention block (for CPU verification w/o diffusers)
# ---------------------------------------------------------------------------

class MockCosmos3TwoWayAttn(nn.Module):
    """Minimal two-way attention block matching Cosmos3 projection names & shapes."""

    def __init__(
        self,
        *,
        hidden_size: int = 128,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 2,
        head_dim: int = 16,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        q_dim = num_attention_heads * head_dim
        kv_dim = num_key_value_heads * head_dim

        # UND pathway
        self.to_q = nn.Linear(hidden_size, q_dim, bias=False)
        self.to_k = nn.Linear(hidden_size, kv_dim, bias=False)
        self.to_v = nn.Linear(hidden_size, kv_dim, bias=False)
        self.norm_q = nn.RMSNorm(head_dim, eps=1e-6)
        self.norm_k = nn.RMSNorm(head_dim, eps=1e-6)
        self.to_out = nn.ModuleList([nn.Linear(q_dim, hidden_size, bias=False)])

        # GEN pathway
        self.add_q_proj = nn.Linear(hidden_size, q_dim, bias=False)
        self.add_k_proj = nn.Linear(hidden_size, kv_dim, bias=False)
        self.add_v_proj = nn.Linear(hidden_size, kv_dim, bias=False)
        self.norm_added_q = nn.RMSNorm(head_dim, eps=1e-6)
        self.norm_added_k = nn.RMSNorm(head_dim, eps=1e-6)
        self.to_add_out = nn.Linear(q_dim, hidden_size, bias=False)

        self.processor = Cosmos3CachedUndAttnProcessor(layer_idx=0, mode="passthrough")


# ---------------------------------------------------------------------------
# Checkpoint probe CLI (Cosmos3-Edge-Policy-DROID or Cosmos3-Nano 1L fallback)
# ---------------------------------------------------------------------------

def _discover_cosmos3_snapshot(explicit_path: Optional[str]) -> Tuple[Optional[Path], str]:
    if explicit_path:
        p = Path(os.path.expanduser(explicit_path))
        return (p if p.exists() else None), str(p)
    candidates = [
        "~/.cache/huggingface/hub/models--nvidia--Cosmos3-Edge-Policy-DROID/snapshots/*",
        "~/.cache/huggingface/hub/models--nvidia--Cosmos3-Nano/snapshots/*",
    ]
    for pattern in candidates:
        hits = sorted(glob.glob(os.path.expanduser(pattern)))
        if hits:
            return Path(hits[0]), hits[0]
    return None, os.path.expanduser(candidates[0])


def run_checkpoint_probe(
    *,
    checkpoint: Optional[str],
    out_path: Optional[str],
    self_test: bool,
) -> Dict[str, Any]:
    if self_test:
        torch.manual_seed(0)
        attn = (
            MockCosmos3TwoWayAttn(
                hidden_size=128,
                num_attention_heads=8,
                num_key_value_heads=2,
                head_dim=16,
            )
            .to(dtype=torch.bfloat16)
            .eval()
        )
        layer = nn.Module()
        layer.self_attn = attn
        mock_model = nn.Module()
        mock_model.layers = nn.ModuleList([layer])

        und = torch.randn(1, 10, 128, dtype=torch.bfloat16)
        gen_a = torch.randn(1, 6, 128, dtype=torch.bfloat16)
        gen_b = gen_a.clone()
        gen_b[0, 0, 0] += 0.5
        cos_u, sin_u = compute_1d_rope_fp32(torch.arange(10), 16, out_dtype=torch.bfloat16)
        cos_g, sin_g = compute_1d_rope_fp32(torch.arange(10, 16), 16, out_dtype=torch.bfloat16)

        with torch.inference_mode():
            _, ref_a = attn.processor.forward_two_way(
                attn, und_hidden=und, gen_hidden=gen_a, cos_und=cos_u, sin_und=sin_u, cos_gen=cos_g, sin_gen=sin_g
            )
            handle = patch_cosmos3_und_kv(mock_model, cfg_mode="cond", mode="capture_und")
            _, cap_a = attn.processor.forward_two_way(
                attn, und_hidden=und, gen_hidden=gen_a, cos_und=cos_u, sin_und=sin_u, cos_gen=cos_g, sin_gen=sin_g
            )
            und_kv = handle.kv_store.finalize()
            handle.set_mode("reuse_und", kv_cache=und_kv)
            _, reuse_a = attn.processor.forward_two_way(
                attn, und_hidden=None, gen_hidden=gen_a, cos_gen=cos_g, sin_gen=sin_g
            )
            _, reuse_b = attn.processor.forward_two_way(
                attn, und_hidden=None, gen_hidden=gen_b, cos_gen=cos_g, sin_gen=sin_g
            )
            handle.unpatch()

        report = {
            "status": "ok",
            "mode": "self_test",
            "has_diffusers": has_diffusers(),
            "nano_36l_bytes_per_token": Cosmos3UndKvCache.expected_bytes_per_token(),
            "captured_bytes": und_kv.actual_bytes(),
            "ref_vs_reuse_max_abs_diff": float((ref_a - reuse_a).abs().max().item()),
            "cap_vs_reuse_bitwise_equal": bool(torch.equal(cap_a, reuse_a)),
            "divergent_branch_max_abs_diff": float((reuse_a - reuse_b).abs().max().item()),
        }
        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    mem_avail = get_mem_available_gib()
    if mem_avail > 0 and mem_avail < MIN_MEM_AVAILABLE_GIB:
        report = {
            "status": "skipped_low_mem_available",
            "mem_available_gib": round(mem_avail, 2),
            "min_required_gib": MIN_MEM_AVAILABLE_GIB,
            "has_diffusers": has_diffusers(),
        }
        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    snap_dir, looked_at = _discover_cosmos3_snapshot(checkpoint)
    if snap_dir is None or not (snap_dir / "transformer" / "config.json").exists():
        report = {
            "status": "skipped_missing_checkpoint",
            "searched_path": looked_at,
            "has_diffusers": has_diffusers(),
            "mem_available_gib": round(mem_avail, 2) if mem_avail > 0 else None,
        }
        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    if not has_diffusers():
        report = {
            "status": "skipped_missing_diffusers",
            "checkpoint_path": str(snap_dir),
            "has_diffusers": False,
            "mem_available_gib": round(mem_avail, 2) if mem_avail > 0 else None,
        }
        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    import inspect
    from diffusers import Cosmos3OmniTransformer

    constructor_params = set(inspect.signature(Cosmos3OmniTransformer.__init__).parameters.keys()) - {"self"}
    constructor_support = {
        key: key in constructor_params
        for key in (
            "hidden_act",
            "qk_norm_for_text",
            "use_und_k_norm_for_gen",
            "action_gen",
            "backbone_type",
            "temporal_compression_factor",
        )
    }

    tcfg = json.loads((snap_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
    num_layers = int(tcfg.get("num_hidden_layers", 36))
    is_nano_full = num_layers >= 36 and int(tcfg.get("hidden_size", 0)) >= 4096

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if is_nano_full:
        # Safety policy: instantiate 1-layer exact-dim config rather than loading 28.26 GiB full shards.
        valid = constructor_params
        cfg_1l = {k: v for k, v in tcfg.items() if k in valid}
        cfg_1l["num_hidden_layers"] = 1
        model = Cosmos3OmniTransformer(**cfg_1l).to(device=device, dtype=torch.bfloat16).eval()
        model.time_embedder.to(dtype=torch.float32)
        probe_kind = "cosmos3_nano_1layer_fallback"
    else:
        transformer_dir = snap_dir / "transformer"
        model = Cosmos3OmniTransformer.from_pretrained(
            str(transformer_dir),
            torch_dtype=torch.bfloat16,
        )
        meta_param_count = sum(1 for param in model.parameters() if param.is_meta)
        if meta_param_count:
            # diffusers 0.39.dev0 lacks part of the Edge policy architecture and leaves those
            # weights on meta. Materialize them so structural UND-KV patching can still be
            # validated; coverage counts below prevent this from being read as full semantic
            # checkpoint validation.
            model = model.to_empty(device="cpu")
        model = model.to(device=device).eval()
        if hasattr(model, "time_embedder"):
            model.time_embedder.to(dtype=torch.float32)
        probe_kind = "full_checkpoint_load"

        checkpoint_keys = set()
        index_path = transformer_dir / "diffusion_pytorch_model.safetensors.index.json"
        if index_path.exists():
            checkpoint_keys = set(json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {}))
        else:
            try:
                from safetensors import safe_open

                for shard in sorted(transformer_dir.glob("*.safetensors")):
                    with safe_open(str(shard), framework="pt") as f:
                        checkpoint_keys.update(f.keys())
            except Exception:
                checkpoint_keys = set()
        model_keys = set(model.state_dict().keys())
        checkpoint_overlap = len(checkpoint_keys & model_keys) if checkpoint_keys else None
        semantic_checkpoint_validation_complete = bool(
            checkpoint_keys and not (checkpoint_keys - model_keys) and not (model_keys - checkpoint_keys)
        )
        checkpoint_coverage = {
            "checkpoint_key_count": len(checkpoint_keys) if checkpoint_keys else None,
            "model_key_count": len(model_keys),
            "overlapping_key_count": checkpoint_overlap,
            "checkpoint_only_key_count": len(checkpoint_keys - model_keys) if checkpoint_keys else None,
            "model_only_key_count": len(model_keys - checkpoint_keys) if checkpoint_keys else None,
            "meta_param_count_materialized": meta_param_count,
            "semantic_checkpoint_validation_complete": semantic_checkpoint_validation_complete,
        }
        if not semantic_checkpoint_validation_complete:
            probe_kind = "full_checkpoint_structural_partial_coverage"

    handle = patch_cosmos3_und_kv(model, cfg_mode="cond", mode="passthrough")
    report = {
        "status": "ok",
        "probe_kind": probe_kind,
        "checkpoint_path": str(snap_dir),
        "device": str(device),
        "config_num_hidden_layers": num_layers,
        "patched_layers": len(handle.processors),
        "nano_36l_bytes_per_token": Cosmos3UndKvCache.expected_bytes_per_token(),
        "mem_available_gib": round(mem_avail, 2) if mem_avail > 0 else None,
        "runtime_environment": runtime_environment_report(),
        "cosmos3_constructor_support": constructor_support,
    }
    if probe_kind.startswith("full_checkpoint"):
        report["probe_expected_bytes_per_token_bf16"] = Cosmos3UndKvCache.expected_bytes_per_token(
            num_layers=num_layers,
            num_key_value_heads=int(tcfg.get("num_key_value_heads", COSMOS3_NANO_KV_HEADS)),
            head_dim=int(tcfg.get("head_dim", COSMOS3_NANO_HEAD_DIM)),
        )
        report["checkpoint_coverage"] = checkpoint_coverage
    handle.unpatch()
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Cosmos3 UND KV cache wrapper & checkpoint probe")
    ap.add_argument("--checkpoint", default=None, help="Path to Cosmos3 snapshot dir")
    ap.add_argument("--self-test", action="store_true", help="Run pure-PyTorch CPU mock self-test")
    ap.add_argument("--out", default=None, help="Optional JSON report path")
    args = ap.parse_args(argv)

    rep = run_checkpoint_probe(checkpoint=args.checkpoint, out_path=args.out, self_test=args.self_test)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
