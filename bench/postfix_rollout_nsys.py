#!/usr/bin/env python3
"""BranchRT Phase-1 Post-Fix Rollout Trace Driver for Nsight Systems (GB10 sm_121).

Self-contained synthetic rollout benchmark wrapped with NVTX ranges for `nsys`:
  1. RoboJEPA-22M-shaped step (L=7, d=512, Hq=Hkv=4, head_dim=128, S=602 [600 vis + 2 extra],
     mlp=2048, qkv=1536, T_kv=8, ctx=2, fp16 autocast, PyTorch SDPA — `flash_attn` absent):
     - Mode A (unfixed post-keep_gpu): CPU scipy SO(3) pose sync + per-layer dynamic 4D RoPE
       (arange/pow/einsum/sin/cos/cat) + full `roll_index` gather KV cache update (+1x KV trans).
     - Mode B (pure-Python fixed): vectorized GPU SO(3) pose + cached 4D RoPE cos/sin tables
       (full-K rotate, exact parity) + in-place ring-buffer KV write (0 transient).
     - Mode B2 (ablation, CUDA-event only): pre-rotated K write (rotates S=602 instead of 4816).
     Note: `features.cpu()` pageable DtoH (~74.6% in baseline) is already eliminated by
     T0_KEEP_GPU=1 and intentionally excluded from both modes.
  2. CEM objective scoring (`objective_rank` -> K2 `traj_risk_reduce`):
     - RoboJEPA 22M goal scoring at B=1024 (H=1 final-step & H=5 full-horizon, V=2, P=300, D=1664).
     - Ensemble risk scoring proxies (M=1 and M=4 at B=1024, H=5; plus M=4, B=4096, H=32).
  3. Segmented top-k (`seg_topk` -> K3 `segmented_topk_select`):
     - Uniform S=1/64/1024, N=1024, K=20 (`torch.topk`).
     - Ragged CSR S=64 & S=1024 (lengths 64..2048): Python loop vs padded masked `torch.topk`
       vs deterministic tie-break sort proxy (no cub::DeviceSegmentedTopK in CCCL <3.3).
  4. LeWM PushT-shaped latent history rollout proxy (depth=6, d=192, heads=16, dim_head=64,
     mlp=2048, history=3, K=300, H=5, fp16 autocast, PyTorch SDPA).

Run with:
  /usr/local/cuda-13.0/bin/nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o postfix_gb10 ~/aimsenv/bin/python -u postfix_rollout_nsys.py --capture-api --out postfix_rollout_results.json
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

MIN_FREE_GIB = 25.0


def mem_available_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    free_b, _ = torch.cuda.mem_get_info()
    return free_b / (1024.0**3)


def check_headroom(projected_gib: float, label: str) -> Tuple[bool, float]:
    avail = mem_available_gib()
    ok = (avail - projected_gib) >= MIN_FREE_GIB
    if not ok:
        print(f"[SKIP] {label}: MemAvail={avail:.2f} GiB, need={projected_gib:.2f} GiB", flush=True)
    return ok, avail


def summarize_ms(samples: List[float]) -> Dict[str, float]:
    arr = np.asarray(samples, dtype=np.float64)
    p25, p50, p75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "median_ms": float(p50),
        "iqr_ms": float(p75 - p25),
        "mean_ms": float(arr.mean()),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }


def nvtx_push(name: str) -> None:
    torch.cuda.nvtx.range_push(name)


def nvtx_pop() -> None:
    torch.cuda.nvtx.range_pop()


# ---------------------------------------------------------------------------
# Pose update: Mode A (CPU scipy sync) vs Mode B (vectorized GPU SO(3))
# ---------------------------------------------------------------------------

def pose_update_cpu_scipy(pose: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    device = pose.device
    pose_np = pose[:, 0].float().cpu().numpy()
    action_np = action[:, 0].float().cpu().numpy()
    b_sz = pose_np.shape[0]
    new_xyz = pose_np[:, :3] + action_np[:, :3]
    mats = [Rotation.from_euler("xyz", t, degrees=False).as_matrix() for t in pose_np[:, 3:6]]
    dmats = [Rotation.from_euler("xyz", t, degrees=False).as_matrix() for t in action_np[:, 3:6]]
    adiff = [dmats[i] @ mats[i] for i in range(b_sz)]
    new_ang = np.stack([Rotation.from_matrix(m).as_euler("xyz", degrees=False) for m in adiff], axis=0)
    new_grip = np.clip(pose_np[:, 6:7] + action_np[:, 6:7], 0.0, 1.0)
    out = np.concatenate([new_xyz, new_ang, new_grip], axis=-1)
    return torch.from_numpy(out).to(device).float()[:, None]


def _euler_xyz_to_mat_gpu(theta: torch.Tensor) -> torch.Tensor:
    cx, cy, cz = torch.cos(theta).unbind(-1)
    sx, sy, sz = torch.sin(theta).unbind(-1)
    return torch.stack(
        [
            torch.stack([cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz], dim=-1),
            torch.stack([cy * sz, cx * cz + sx * sy * sz, cx * sy * sz - cz * sx], dim=-1),
            torch.stack([-sy, cy * sx, cx * cy], dim=-1),
        ],
        dim=-2,
    )


def _mat_to_euler_xyz_gpu(r_mat: torch.Tensor) -> torch.Tensor:
    sy = torch.clamp(-r_mat[..., 2, 0], -1.0, 1.0)
    y = torch.asin(sy)
    cy = torch.cos(y)
    ns = cy.abs() > 1e-6
    x = torch.where(ns, torch.atan2(r_mat[..., 2, 1], r_mat[..., 2, 2]), torch.atan2(-r_mat[..., 1, 2], r_mat[..., 1, 1]))
    z = torch.where(ns, torch.atan2(r_mat[..., 1, 0], r_mat[..., 0, 0]), torch.zeros_like(y))
    return torch.stack([x, y, z], dim=-1)


def pose_update_gpu(pose: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    p = pose[:, 0].float()
    a = action[:, 0].float()
    new_xyz = p[:, :3] + a[:, :3]
    new_ang = _mat_to_euler_xyz_gpu(torch.bmm(_euler_xyz_to_mat_gpu(a[:, 3:6]), _euler_xyz_to_mat_gpu(p[:, 3:6])))
    new_grip = torch.clamp(p[:, 6:7] + a[:, 6:7], 0.0, 1.0)
    return torch.cat([new_xyz, new_ang, new_grip], dim=-1).unsqueeze(1)


# ---------------------------------------------------------------------------
# 4D Axial RoPE: Mode A (exact modules.py uncached) vs Mode B (cached cos/sin)
# ---------------------------------------------------------------------------

def rotate_dynamic(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Exact mirror of robo_jepa modules.py:rotate_queries_or_keys (interleave=False)."""
    d = x.size(-1)
    omega = torch.arange(d // 2, dtype=x.dtype, device=x.device)
    omega = omega / (d / 2.0)
    omega = 1.0 / (10000.0**omega)
    freq = torch.einsum("..., f -> ... f", pos, omega)
    emb_sin = freq.sin().squeeze(-1).repeat(1, 1, 1, 2)
    emb_cos = freq.cos().squeeze(-1).repeat(1, 1, 1, 2)
    y = x.unflatten(-1, (-1, 2))
    y1, y2 = y.unbind(dim=-1)
    y = torch.stack((-y2, y1), dim=-1).flatten(-2)
    return (x * emb_cos) + (y * emb_sin)


def separate_positions(
    ids: torch.Tensor, gh: int = 15, gw: int = 20, gv: int = 2, extra_tokens: int = 0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tpf = gh * gw * gv
    if extra_tokens == 0:
        f_ids = ids // tpf
        rem = ids % tpf
        v_ids = rem // (gh * gw)
        rem2 = rem % (gh * gw)
        h_ids = rem2 // gw
        w_ids = rem2 % gw
    else:
        f_ids = ids // tpf
        rem = ids % tpf
        v_ids = rem // (gh * gw)
        rem2 = rem % (gh * gw)
        h_ids = rem2 // gw
        w_ids = rem2 % gw
    return f_ids, h_ids, w_ids, v_ids


def rope_mode_a_uncached(
    q: torch.Tensor,
    k: torch.Tensor,
    t_off: int,
    t_kv: int = 8,
    gh: int = 15,
    gw: int = 20,
    gv: int = 2,
    extra: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reproduces modules.py:380-560 dynamic 4D axial RoPE every layer."""
    b_sz, h_q, n_q, d_h = q.shape
    _, h_k, n_k, _ = k.shape
    tpf = gh * gw * gv  # 600
    tps = tpf + extra   # 602
    t_q = 1
    d_dim = h_dim = w_dim = v_dim = int(2 * ((d_h // 4) // 2))  # 32 each

    mask_q = torch.arange((t_kv - t_q) * tpf, t_kv * tpf, device=q.device)
    mask_k = torch.arange(t_kv * tpf, device=q.device)
    dm_q, hm_q, wm_q, vm_q = separate_positions(mask_q, gh, gw, gv, extra)
    dm_k, hm_k, wm_k, vm_k = separate_positions(mask_k, gh, gw, gv, extra)
    dm_q = dm_q + t_off
    dm_k = dm_k + t_off

    q_ = q.reshape(b_sz, h_q, t_q, tps, d_h)
    q_vis, q_ext = q_[:, :, :, :-extra].reshape(b_sz, h_q, t_q * tpf, d_h), q_[:, :, :, -extra:].reshape(b_sz, h_q, t_q * extra, d_h)
    k_ = k.reshape(b_sz, h_k, t_kv, tps, d_h)
    k_vis, k_ext = k_[:, :, :, :-extra].reshape(b_sz, h_k, t_kv * tpf, d_h), k_[:, :, :, -extra:].reshape(b_sz, h_k, t_kv * extra, d_h)

    s = 0
    qd = rotate_dynamic(q_vis[..., s : s + d_dim], dm_q)
    kd = rotate_dynamic(k_vis[..., s : s + d_dim], dm_k)
    em_q = (torch.arange((t_kv - t_q) * extra, t_kv * extra, device=q.device) // extra) + t_off
    em_k = (torch.arange(t_kv * extra, device=q.device) // extra) + t_off
    q_ext = torch.cat([rotate_dynamic(q_ext[..., s : s + d_dim], em_q), q_ext[..., s + d_dim :]], dim=-1)
    k_ext = torch.cat([rotate_dynamic(k_ext[..., s : s + d_dim], em_k), k_ext[..., s + d_dim :]], dim=-1)
    s += d_dim
    qh = rotate_dynamic(q_vis[..., s : s + h_dim], hm_q)
    kh = rotate_dynamic(k_vis[..., s : s + h_dim], hm_k)
    s += h_dim
    qw = rotate_dynamic(q_vis[..., s : s + w_dim], wm_q)
    kw = rotate_dynamic(k_vis[..., s : s + w_dim], wm_k)
    s += w_dim
    qv = rotate_dynamic(q_vis[..., s : s + v_dim], vm_q)
    kv = rotate_dynamic(k_vis[..., s : s + v_dim], vm_k)

    q_vis = torch.cat([qd, qh, qw, qv], dim=-1).reshape(b_sz, h_q, t_q, tpf, d_h)
    k_vis = torch.cat([kd, kh, kw, kv], dim=-1).reshape(b_sz, h_k, t_kv, tpf, d_h)
    q_out = torch.cat([q_vis, q_ext.reshape(b_sz, h_q, t_q, extra, d_h)], dim=3).reshape(b_sz, h_q, n_q, d_h)
    k_out = torch.cat([k_vis, k_ext.reshape(b_sz, h_k, t_kv, extra, d_h)], dim=3).reshape(b_sz, h_k, n_k, d_h)
    return q_out, k_out


class CachedAxialRoPE4D:
    """Pure-Python cached 4D axial RoPE cos/sin table matching rope_mode_a_uncached."""

    def __init__(
        self,
        t_kv: int = 8,
        gh: int = 15,
        gw: int = 20,
        gv: int = 2,
        extra: int = 2,
        d_h: int = 128,
        max_t_off: int = 16,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        self.t_kv = t_kv
        self.tpf = gh * gw * gv
        self.tps = self.tpf + extra
        self.extra = extra
        self.d_h = d_h
        d_slab = d_h // 4  # 32

        # Compute full 4D cos/sin tables for every absolute frame t in [0, max_t_off + t_kv)
        omega = 1.0 / (10000.0 ** (torch.arange(d_slab // 2, device=device, dtype=torch.float32) / (d_slab / 2.0)))

        def build_1d(pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            freq = torch.outer(pos.float(), omega)  # [N, 16]
            return freq.cos().repeat(1, 2), freq.sin().repeat(1, 2)  # [N, 32]

        spatial_ids = torch.arange(self.tpf, device=device)
        _, hm, wm, vm = separate_positions(spatial_ids, gh, gw, gv, extra)
        ch, sh = build_1d(hm)
        cw, sw = build_1d(wm)
        cv, sv = build_1d(vm)

        total_t = max_t_off + t_kv
        cos_frames = []
        sin_frames = []
        for t_abs in range(total_t):
            d_pos_vis = torch.full((self.tpf,), float(t_abs), device=device)
            cd_v, sd_v = build_1d(d_pos_vis)
            c_vis = torch.cat([cd_v, ch, cw, cv], dim=-1)  # [600, 128]
            s_vis = torch.cat([sd_v, sh, sw, sv], dim=-1)  # [600, 128]

            # Extra tokens: only d_dim rotated, rest identity (cos=1, sin=0)
            d_pos_ext = torch.full((extra,), float(t_abs), device=device)
            cd_e, sd_e = build_1d(d_pos_ext)
            c_ext = torch.ones((extra, d_h), device=device, dtype=torch.float32)
            s_ext = torch.zeros((extra, d_h), device=device, dtype=torch.float32)
            c_ext[:, :d_slab] = cd_e
            s_ext[:, :d_slab] = sd_e

            cos_frames.append(torch.cat([c_vis, c_ext], dim=0))  # [602, 128]
            sin_frames.append(torch.cat([s_vis, s_ext], dim=0))  # [602, 128]

        # [total_t, 602, 128]
        self.cos_table = torch.stack(cos_frames, dim=0).to(dtype).contiguous()
        self.sin_table = torch.stack(sin_frames, dim=0).to(dtype).contiguous()

    @staticmethod
    def _apply_rot(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        y = x.view(*x.shape[:-1], -1, 2)
        y_rot = torch.stack((-y[..., 1], y[..., 0]), dim=-1).flatten(-2)
        return (x * cos) + (y_rot * sin)

    def apply_qk_full(self, q: torch.Tensor, k: torch.Tensor, t_off: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Drop-in Mode B: rotates Q (602) and full K (T_kv * 602) using cached tables."""
        c_k = self.cos_table[t_off : t_off + self.t_kv].reshape(1, 1, self.t_kv * self.tps, self.d_h)
        s_k = self.sin_table[t_off : t_off + self.t_kv].reshape(1, 1, self.t_kv * self.tps, self.d_h)
        c_q = self.cos_table[t_off + self.t_kv - 1 : t_off + self.t_kv].reshape(1, 1, self.tps, self.d_h)
        s_q = self.sin_table[t_off + self.t_kv - 1 : t_off + self.t_kv].reshape(1, 1, self.tps, self.d_h)
        return self._apply_rot(q, c_q, s_q), self._apply_rot(k, c_k, s_k)

    def apply_single(self, x: torch.Tensor, t_abs: int) -> torch.Tensor:
        """Mode B2 ablation: rotate single step [B, H, 602, D] before writing K into cache."""
        c = self.cos_table[t_abs : t_abs + 1].reshape(1, 1, self.tps, self.d_h)
        s = self.sin_table[t_abs : t_abs + 1].reshape(1, 1, self.tps, self.d_h)
        return self._apply_rot(x, c, s)


# ---------------------------------------------------------------------------
# RoboJEPA-22M Synthetic Rollout Step (PyTorch SDPA; flash_attn absent)
# ---------------------------------------------------------------------------

class RoboJEPARolloutLayer(nn.Module):
    def __init__(self, d_model: int = 512, n_heads: int = 4, mlp_dim: int = 2048) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_h = d_model // n_heads
        self.norm1 = nn.RMSNorm(d_model, eps=1e-6)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.proj = nn.Linear(d_model, d_model, bias=True)
        self.norm2 = nn.RMSNorm(d_model, eps=1e-6)
        self.fc1 = nn.Linear(d_model, mlp_dim, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(mlp_dim, d_model, bias=True)


def run_robojepa_step(
    layers: nn.ModuleList,
    x: torch.Tensor,
    pose: torch.Tensor,
    action: torch.Tensor,
    k_cache: List[torch.Tensor],
    v_cache: List[torch.Tensor],
    roll_idx: torch.Tensor,
    rope_cache: CachedAxialRoPE4D,
    mode: str,
    t_off: int = 3,
    slot_ptr: int = 7,
    use_nvtx: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run one rollout step across all L=7 layers in mode in {'A_unfixed', 'B_fixed', 'B2_prerot'}."""
    b_sz, tps, d_model = x.shape
    t_kv = k_cache[0].shape[2]
    n_heads = layers[0].n_heads
    d_h = layers[0].d_h

    if use_nvtx:
        nvtx_push("pose_update")
    if mode == "A_unfixed":
        new_pose = pose_update_cpu_scipy(pose, action)
    else:
        new_pose = pose_update_gpu(pose, action)
    if use_nvtx:
        nvtx_pop()

    with torch.amp.autocast("cuda", dtype=torch.float16):
        h = x
        for l_idx, lyr in enumerate(layers):
            if use_nvtx:
                nvtx_push("attn")
            hn = lyr.norm1(h)
            qkv = lyr.qkv(hn).unflatten(-1, (3, n_heads, d_h)).permute(2, 0, 3, 1, 4)
            q, k_new, v_new = qkv[0], qkv[1], qkv[2]  # [B, H, 602, 128]
            if use_nvtx:
                nvtx_pop()

            if mode == "B2_prerot":
                if use_nvtx:
                    nvtx_push("rope")
                q = rope_cache.apply_single(q, t_off + t_kv - 1)
                k_new = rope_cache.apply_single(k_new, t_off + t_kv - 1)
                if use_nvtx:
                    nvtx_pop()

            if use_nvtx:
                nvtx_push("kv_update")
            if mode == "A_unfixed":
                # modules.py:875-885 roll_index gather (allocates +1x KV while old stays live)
                r_idx = torch.arange(1, t_kv + 1, device=x.device) % t_kv
                rk = k_cache[l_idx][:, :, r_idx]
                rv = v_cache[l_idx][:, :, r_idx]
                rk[:, :, t_kv - 1 : t_kv].copy_(k_new.unsqueeze(2))
                rv[:, :, t_kv - 1 : t_kv].copy_(v_new.unsqueeze(2))
                k_attn = rk.reshape(b_sz, n_heads, t_kv * tps, d_h)
                v_attn = rv.reshape(b_sz, n_heads, t_kv * tps, d_h)
                # Explicit release after step in real world_model; keep live during attn
            else:
                # In-place ring buffer write (0 transient allocation)
                k_cache[l_idx][:, :, slot_ptr : slot_ptr + 1].copy_(k_new.unsqueeze(2))
                v_cache[l_idx][:, :, slot_ptr : slot_ptr + 1].copy_(v_new.unsqueeze(2))
                k_attn = k_cache[l_idx].reshape(b_sz, n_heads, t_kv * tps, d_h)
                v_attn = v_cache[l_idx].reshape(b_sz, n_heads, t_kv * tps, d_h)
            if use_nvtx:
                nvtx_pop()

            if mode == "A_unfixed":
                if use_nvtx:
                    nvtx_push("rope")
                q, k_attn = rope_mode_a_uncached(q, k_attn, t_off=t_off, t_kv=t_kv)
                if use_nvtx:
                    nvtx_pop()
            elif mode == "B_fixed":
                if use_nvtx:
                    nvtx_push("rope")
                q, k_attn = rope_cache.apply_qk_full(q, k_attn, t_off=t_off)
                if use_nvtx:
                    nvtx_pop()

            if use_nvtx:
                nvtx_push("attn")
            ao = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=False)
            ao = ao.transpose(1, 2).reshape(b_sz, tps, d_model)
            h = h + lyr.proj(ao)
            if use_nvtx:
                nvtx_pop()

            if use_nvtx:
                nvtx_push("mlp")
            m = lyr.fc2(lyr.act(lyr.fc1(lyr.norm2(h))))
            h = h + m
            if use_nvtx:
                nvtx_pop()

            if mode == "A_unfixed":
                del rk, rv, k_attn, v_attn
    return h, new_pose


def bench_robojepa(capture_api: bool) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "flash_attn_pkg_installed": importlib.util.find_spec("flash_attn") is not None,
        "sdpa_backends_enabled": {
            "flash": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
            "math": torch.backends.cuda.math_sdp_enabled(),
        },
        "configs": [],
    }
    L, d_model, n_heads, d_h, mlp_dim, t_kv, tps = 7, 512, 4, 128, 2048, 8, 602
    layers = nn.ModuleList([RoboJEPARolloutLayer(d_model, n_heads, mlp_dim) for _ in range(L)]).cuda().eval()
    rope_cache = CachedAxialRoPE4D(t_kv=t_kv, gh=15, gw=20, gv=2, extra=2, d_h=d_h, device="cuda", dtype=torch.float16)

    # Parity check: Mode A uncached RoPE vs Mode B cached RoPE (fp16 tolerance)
    torch.manual_seed(42)
    q_chk = torch.randn(2, n_heads, tps, d_h, device="cuda", dtype=torch.float16)
    k_chk = torch.randn(2, n_heads, t_kv * tps, d_h, device="cuda", dtype=torch.float16)
    qa, ka = rope_mode_a_uncached(q_chk, k_chk, t_off=3, t_kv=t_kv)
    qb, kb = rope_cache.apply_qk_full(q_chk, k_chk, t_off=3)
    out["rope_parity"] = {
        "q_max_abs_diff": float((qa - qb).abs().max().item()),
        "k_max_abs_diff": float((ka - kb).abs().max().item()),
    }
    # Parity check: GPU pose vs scipy pose
    p_chk = torch.randn(64, 1, 7, device="cuda") * 0.4
    p_chk[:, :, 6].clamp_(0.0, 1.0)
    a_chk = torch.randn(64, 1, 7, device="cuda") * 0.08
    out["pose_max_abs_diff"] = float((pose_update_cpu_scipy(p_chk, a_chk) - pose_update_gpu(p_chk, a_chk)).abs().max().item())

    for B in [128, 256]:
        kv_gib = L * 2 * B * n_heads * t_kv * tps * d_h * 2 / (1024.0**3)
        ok, avail = check_headroom(kv_gib * 2.3 + 2.0, f"robojepa_22m_B{B}")
        if not ok:
            out["configs"].append({"B": B, "skipped": True, "mem_avail_gib": avail})
            continue

        x = torch.randn(B, tps, d_model, device="cuda", dtype=torch.float16)
        pose = torch.randn(B, 1, 7, device="cuda", dtype=torch.float32) * 0.4
        pose[:, :, 6].clamp_(0.0, 1.0)
        action = torch.randn(B, 1, 7, device="cuda", dtype=torch.float32) * 0.08
        k_cache = [torch.randn(B, n_heads, t_kv, tps, d_h, device="cuda", dtype=torch.float16) for _ in range(L)]
        v_cache = [torch.randn(B, n_heads, t_kv, tps, d_h, device="cuda", dtype=torch.float16) for _ in range(L)]
        roll_idx = torch.arange(1, t_kv + 1, device="cuda") % t_kv

        cfg_res: Dict[str, Any] = {"B": B, "kv_gib": kv_gib, "modes": {}}
        for mode in ("A_unfixed", "B_fixed", "B2_prerot"):
            # Warmup outside profiler range
            with torch.no_grad():
                for _ in range(3):
                    _ = run_robojepa_step(layers, x, pose, action, k_cache, v_cache, roll_idx, rope_cache, mode, use_nvtx=False)
            torch.cuda.synchronize()
            base_alloc = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()

            iters = 5 if B == 128 else 4
            wall_ms: List[float] = []
            ev_ms: List[float] = []
            # Capture Mode A, Mode B, and Mode B2 at B=128 in nsys (outer range separates modes cleanly)
            do_profile_here = capture_api and (B == 128 and mode in ("A_unfixed", "B_fixed", "B2_prerot"))
            if do_profile_here:
                nvtx_push(f"RJ22M_B{B}_{mode}")
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            with torch.no_grad():
                for _ in range(iters):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    s_ev.record()
                    _ = run_robojepa_step(
                        layers, x, pose, action, k_cache, v_cache, roll_idx, rope_cache, mode, use_nvtx=do_profile_here
                    )
                    e_ev.record()
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    wall_ms.append((t1 - t0) * 1000.0)
                    ev_ms.append(float(s_ev.elapsed_time(e_ev)))
            if do_profile_here:
                nvtx_pop()

            peak_alloc = torch.cuda.max_memory_allocated()
            cfg_res["modes"][mode] = {
                "wall": summarize_ms(wall_ms),
                "cuda_event": summarize_ms(ev_ms),
                "base_alloc_gib": base_alloc / (1024.0**3),
                "peak_alloc_gib": peak_alloc / (1024.0**3),
                "transient_alloc_gib": max(0, peak_alloc - base_alloc) / (1024.0**3),
            }
            print(
                f"[RJ22M] B={B} {mode:10s} | wall={cfg_res['modes'][mode]['wall']['median_ms']:6.2f} ms | "
                f"ev={cfg_res['modes'][mode]['cuda_event']['median_ms']:6.2f} ms | "
                f"+trans={cfg_res['modes'][mode]['transient_alloc_gib']:.2f} GiB",
                flush=True,
            )

        a_w = cfg_res["modes"]["A_unfixed"]["wall"]["median_ms"]
        b_w = cfg_res["modes"]["B_fixed"]["wall"]["median_ms"]
        b2_w = cfg_res["modes"]["B2_prerot"]["wall"]["median_ms"]
        cfg_res["speedup_B_over_A_wall"] = a_w / max(b_w, 1e-9)
        cfg_res["speedup_B2_over_A_wall"] = a_w / max(b2_w, 1e-9)
        out["configs"].append(cfg_res)
        del x, pose, action, k_cache, v_cache, roll_idx
        gc.collect()
        torch.cuda.empty_cache()

    return out


# ---------------------------------------------------------------------------
# K2 (`objective_rank`) & K3 (`seg_topk`) synthetic stages
# ---------------------------------------------------------------------------

def bench_k2_k3(capture_api: bool) -> Dict[str, Any]:
    results: Dict[str, Any] = {"k2_objective_rank": {}, "k3_seg_topk": {}}

    # K2-a: RoboJEPA 22M final-step goal scoring (H=1, B=1024, V=2, P=300, D=1664, fp16 -> fp32 accum)
    for H, label in [(1, "rj22m_H1_B1024_L1"), (5, "rj22m_H5_B1024_L1")]:
        z_gib = 1024 * H * 2 * 300 * 1664 * 2 / (1024.0**3)
        ok, _ = check_headroom(z_gib * 2.5, label)
        if not ok:
            results["k2_objective_rank"][label] = {"skipped": True}
            continue
        z = torch.randn(1024, H, 2, 300, 1664, device="cuda", dtype=torch.float16)
        g = torch.randn(1, 1, 2, 300, 1664, device="cuda", dtype=torch.float16)
        w = torch.tensor([0.5, 0.5], device="cuda", dtype=torch.float32)

        def score_eager() -> torch.Tensor:
            d = -torch.mean(torch.abs((z - g).float()), dim=(-2, -1))  # [B, H, V]
            return (d * w).sum(dim=-1).sum(dim=-1)

        def score_compiled() -> torch.Tensor:
            return torch.sum(w * (-torch.abs(z.float() - g.float()).mean(dim=(-2, -1))), dim=(-2, -1))

        # Warmup
        for _ in range(5):
            _ = score_eager()
        torch.cuda.synchronize()
        base_a = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

        ev_ms: List[float] = []
        s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        do_nvtx = capture_api and label == "rj22m_H1_B1024_L1"
        if do_nvtx:
            nvtx_push("K2_rj22m_H1_B1024")
        for _ in range(15):
            if do_nvtx:
                nvtx_push("objective_rank")
            s_ev.record()
            _ = score_eager()
            e_ev.record()
            torch.cuda.synchronize()
            if do_nvtx:
                nvtx_pop()
            ev_ms.append(float(s_ev.elapsed_time(e_ev)))
        if do_nvtx:
            nvtx_pop()
        peak_a = torch.cuda.max_memory_allocated()
        t_stat = summarize_ms(ev_ms)
        bytes_read = z.numel() * 2 + g.numel() * 2
        results["k2_objective_rank"][label] = {
            **t_stat,
            "z_gib": z_gib,
            "transient_alloc_gib": max(0, peak_a - base_a) / (1024.0**3),
            "eff_read_gb_s": bytes_read / 1e9 / (t_stat["median_ms"] * 1e-3),
        }
        print(
            f"[K2] {label:22s} med={t_stat['median_ms']:6.3f} ms | "
            f"+trans={results['k2_objective_rank'][label]['transient_alloc_gib']:.2f} GiB | "
            f"read_bw={results['k2_objective_rank'][label]['eff_read_gb_s']:.1f} GB/s",
            flush=True,
        )
        del z, g
        gc.collect()
        torch.cuda.empty_cache()

    # K2-b: Ensemble risk scoring proxies (M=1, M=4 at B=1024 H=5; M=4 at B=4096 H=32)
    for M, B, H, label in [
        (1, 1024, 5, "ens_M1_B1024_H5"),
        (4, 1024, 5, "ens_M4_B1024_H5"),
        (4, 4096, 32, "ens_M4_B4096_H32"),
    ]:
        r = torch.randn(M, B, H, device="cuda", dtype=torch.float32)
        gammas = (0.99 ** torch.arange(H, device="cuda", dtype=torch.float32)).view(1, 1, H)

        def ens_risk() -> torch.Tensor:
            g_mb = (r * gammas).sum(dim=-1)
            mu = g_mb.mean(dim=0)
            std = torch.sqrt(g_mb.var(dim=0, unbiased=False) + 1e-12)
            return mu - 0.5 * std

        for _ in range(10):
            _ = ens_risk()
        torch.cuda.synchronize()
        ev_ms, wall_ms = [], []
        s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        do_nvtx = capture_api and label == "ens_M4_B1024_H5"
        if do_nvtx:
            nvtx_push("K2_ens_M4_B1024_H5")
        for _ in range(40):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if do_nvtx:
                nvtx_push("objective_rank")
            s_ev.record()
            _ = ens_risk()
            e_ev.record()
            torch.cuda.synchronize()
            if do_nvtx:
                nvtx_pop()
            t1 = time.perf_counter()
            ev_ms.append(float(s_ev.elapsed_time(e_ev)))
            wall_ms.append((t1 - t0) * 1000.0)
        if do_nvtx:
            nvtx_pop()
        results["k2_objective_rank"][label] = {
            "cuda_event": summarize_ms(ev_ms),
            "wall": summarize_ms(wall_ms),
            "bytes_mb": r.numel() * 4 / 1e6,
        }
        print(
            f"[K2] {label:22s} ev={results['k2_objective_rank'][label]['cuda_event']['median_ms']:6.3f} ms | "
            f"wall={results['k2_objective_rank'][label]['wall']['median_ms']:6.3f} ms",
            flush=True,
        )

    # K3: Segmented top-k (uniform & ragged CSR)
    rng = np.random.default_rng(1234)
    for S, N, K, label in [(1, 1024, 20, "uniform_S1_N1024_K20"), (64, 1024, 20, "uniform_S64_N1024_K20"), (1024, 1024, 20, "uniform_S1024_N1024_K20")]:
        scores = torch.randn(S, N, device="cuda", dtype=torch.float32)
        for _ in range(10):
            _ = torch.topk(scores, K, dim=-1, largest=True, sorted=True)
        torch.cuda.synchronize()
        ev_ms, wall_ms = [], []
        s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        do_nvtx = capture_api and label == "uniform_S1_N1024_K20"
        if do_nvtx:
            nvtx_push("K3_uniform_S1_N1024")
        for _ in range(40):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if do_nvtx:
                nvtx_push("seg_topk")
            s_ev.record()
            _ = torch.topk(scores, K, dim=-1, largest=True, sorted=True)
            e_ev.record()
            torch.cuda.synchronize()
            if do_nvtx:
                nvtx_pop()
            t1 = time.perf_counter()
            ev_ms.append(float(s_ev.elapsed_time(e_ev)))
            wall_ms.append((t1 - t0) * 1000.0)
        if do_nvtx:
            nvtx_pop()
        results["k3_seg_topk"][label] = {"cuda_event": summarize_ms(ev_ms), "wall": summarize_ms(wall_ms)}
        print(
            f"[K3] {label:26s} ev={results['k3_seg_topk'][label]['cuda_event']['median_ms']:6.3f} ms | "
            f"wall={results['k3_seg_topk'][label]['wall']['median_ms']:6.3f} ms",
            flush=True,
        )

    # Ragged CSR variable segment lengths (64..2048, K=20)
    for S in [64, 1024]:
        lens = rng.integers(64, 2049, size=S)
        max_len = int(lens.max())
        total = int(lens.sum())
        offsets = np.zeros(S + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(lens)
        flat = torch.randn(total, device="cuda", dtype=torch.float32)
        padded = torch.full((S, max_len), float("-inf"), device="cuda", dtype=torch.float32)
        for i in range(S):
            padded[i, : lens[i]] = flat[offsets[i] : offsets[i + 1]]
        # Deterministic tie-break key proxy: argsort(stable=True) on padded masked scores
        offsets_list = offsets.tolist()
        K = 20

        def ragged_loop() -> List[Tuple[torch.Tensor, torch.Tensor]]:
            return [torch.topk(flat[offsets_list[i] : offsets_list[i + 1]], K, largest=True, sorted=True) for i in range(S)]

        def ragged_padded_topk() -> Tuple[torch.Tensor, torch.Tensor]:
            return torch.topk(padded, K, dim=-1, largest=True, sorted=True)

        def ragged_det_sort_proxy() -> torch.Tensor:
            # Stable argsort guarantees deterministic smallest-index tie breaking in eager PyTorch
            return torch.argsort(padded, dim=-1, descending=True, stable=True)[:, :K]

        for fn_name, fn in [("py_loop", ragged_loop), ("padded_topk", ragged_padded_topk), ("det_stable_argsort", ragged_det_sort_proxy)]:
            iters = 10 if (S == 1024 and fn_name == "py_loop") else 30
            for _ in range(3):
                _ = fn()
            torch.cuda.synchronize()
            ev_ms, wall_ms = [], []
            s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            do_nvtx = capture_api and (S == 64 and fn_name in ("py_loop", "padded_topk"))
            if do_nvtx:
                nvtx_push(f"K3_ragged_S{S}_{fn_name}")
            for _ in range(iters):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                if do_nvtx:
                    nvtx_push("seg_topk")
                s_ev.record()
                _ = fn()
                e_ev.record()
                torch.cuda.synchronize()
                if do_nvtx:
                    nvtx_pop()
                t1 = time.perf_counter()
                ev_ms.append(float(s_ev.elapsed_time(e_ev)))
                wall_ms.append((t1 - t0) * 1000.0)
            if do_nvtx:
                nvtx_pop()
            key = f"ragged_S{S}_{fn_name}"
            results["k3_seg_topk"][key] = {
                "S": S,
                "total_elems": total,
                "max_len": max_len,
                "mean_len": float(lens.mean()),
                "cuda_event": summarize_ms(ev_ms),
                "wall": summarize_ms(wall_ms),
            }
            print(
                f"[K3] {key:26s} ev={results['k3_seg_topk'][key]['cuda_event']['median_ms']:6.3f} ms | "
                f"wall={results['k3_seg_topk'][key]['wall']['median_ms']:6.3f} ms",
                flush=True,
            )

    return results


# ---------------------------------------------------------------------------
# LeWM PushT-shaped latent history rollout proxy (depth=6, d=192, h=16, dh=64)
# ---------------------------------------------------------------------------

class LeWMBlock(nn.Module):
    def __init__(self, d_in: int = 192, heads: int = 16, d_h: int = 64, mlp_dim: int = 2048) -> None:
        super().__init__()
        inner = heads * d_h  # 1024
        self.heads = heads
        self.d_h = d_h
        self.norm1 = nn.LayerNorm(d_in)
        self.to_qkv = nn.Linear(d_in, inner * 3, bias=False)
        self.to_out = nn.Linear(inner, d_in, bias=False)
        self.norm2 = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, mlp_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(mlp_dim, d_in)


def bench_lewm_pusht(capture_api: bool) -> Dict[str, Any]:
    """ARPredictor proxy from lewm config (depth=6, hidden=192, heads=16, dim_head=64, mlp=2048)."""
    depth, d_in, heads, d_h, mlp_dim = 6, 192, 16, 64, 2048
    history, K, H = 3, 300, 5
    blocks = nn.ModuleList([LeWMBlock(d_in, heads, d_h, mlp_dim) for _ in range(depth)]).cuda().eval()
    goal = torch.randn(1, d_in, device="cuda", dtype=torch.float16)

    def rollout_once(use_nvtx: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        z_hist = torch.randn(K, history, d_in, device="cuda", dtype=torch.float16)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            for _ in range(H):
                h = z_hist
                for blk in blocks:
                    if use_nvtx:
                        nvtx_push("attn")
                    hn = blk.norm1(h)
                    qkv = blk.to_qkv(hn).unflatten(-1, (3, blk.heads, blk.d_h)).permute(2, 0, 3, 1, 4)
                    ao = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=True)
                    h = h + blk.to_out(ao.transpose(1, 2).reshape(K, history, -1))
                    if use_nvtx:
                        nvtx_pop()
                    if use_nvtx:
                        nvtx_push("mlp")
                    h = h + blk.fc2(blk.act(blk.fc1(blk.norm2(h))))
                    if use_nvtx:
                        nvtx_pop()
                if use_nvtx:
                    nvtx_push("kv_update")
                z_next = h[:, -1:, :]
                z_hist = torch.cat([z_hist[:, 1:, :], z_next], dim=1)
                if use_nvtx:
                    nvtx_pop()
            if use_nvtx:
                nvtx_push("objective_rank")
            cost = ((z_hist[:, -1, :] - goal).float() ** 2).sum(dim=-1)
            if use_nvtx:
                nvtx_pop()
            if use_nvtx:
                nvtx_push("seg_topk")
            top = torch.topk(cost, 20, largest=False, sorted=True)
            if use_nvtx:
                nvtx_pop()
        return top.values, top.indices

    with torch.no_grad():
        for _ in range(5):
            _ = rollout_once(False)
    torch.cuda.synchronize()

    ev_ms, wall_ms = [], []
    s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    if capture_api:
        nvtx_push("LEWM_PushT_K300_H5")
    with torch.no_grad():
        for _ in range(25):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            s_ev.record()
            _ = rollout_once(capture_api)
            e_ev.record()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            ev_ms.append(float(s_ev.elapsed_time(e_ev)))
            wall_ms.append((t1 - t0) * 1000.0)
    if capture_api:
        nvtx_pop()

    res = {
        "depth": depth,
        "d_in": d_in,
        "heads": heads,
        "d_h": d_h,
        "mlp_dim": mlp_dim,
        "history": history,
        "K": K,
        "H": H,
        "cuda_event": summarize_ms(ev_ms),
        "wall": summarize_ms(wall_ms),
        "note": "ARPredictor shape matches lewm checkpoints/lewm/config.json (DROID/PushT predictor arch)",
    }
    print(
        f"[LEWM] K={K} H={H} hist={history} | ev={res['cuda_event']['median_ms']:6.3f} ms | "
        f"wall={res['wall']['median_ms']:6.3f} ms",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-api", action="store_true", help="Emit cudaProfilerStart/Stop for nsys")
    parser.add_argument("--out", type=str, default="postfix_rollout_results.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("=== BranchRT Post-Fix Rollout nsys Driver (GB10 sm_121) ===", flush=True)
    # Brief warmup to raise SM clocks before capturing
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    for _ in range(30):
        _ = torch.matmul(a, b)
    torch.cuda.synchronize()
    del a, b
    torch.cuda.empty_cache()

    if args.capture_api:
        torch.cuda.profiler.start()
    rj = bench_robojepa(args.capture_api)
    k2k3 = bench_k2_k3(args.capture_api)
    lewm = bench_lewm_pusht(args.capture_api)
    if args.capture_api:
        torch.cuda.profiler.stop()

    elapsed_s = time.perf_counter() - t0
    payload = {
        "schema": "branchrt.gate0.postfix_nsys.v1",
        "elapsed_s": round(elapsed_s, 2),
        "capture_api": args.capture_api,
        "hostname": platform.node(),
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "mem_avail_end_gib": round(mem_available_gib(), 3),
        "robojepa_22m": rj,
        "k2_k3": k2k3,
        "lewm_pusht": lewm,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"=== DONE in {elapsed_s:.1f} s | MemAvail={payload['mem_avail_end_gib']:.2f} GiB | Wrote {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
