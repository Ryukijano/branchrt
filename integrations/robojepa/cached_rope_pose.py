"""Pure-Python GPU fixes for RoboJEPA, kept outside the read-only research repo.

- Vectorized GPU SO(3) pose integration (DROID / action-only / state-delta).
- Cached 4D axial RoPE tables and a fast rotate function.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch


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
    x = torch.where(
        ns,
        torch.atan2(r_mat[..., 2, 1], r_mat[..., 2, 2]),
        torch.atan2(-r_mat[..., 1, 2], r_mat[..., 1, 1]),
    )
    z = torch.where(
        ns,
        torch.atan2(r_mat[..., 1, 0], r_mat[..., 0, 0]),
        torch.zeros_like(y),
    )
    return torch.stack([x, y, z], dim=-1)


def pose_update_gpu(
    pose: torch.Tensor,
    action: torch.Tensor,
    embodiment_ids: Optional[torch.Tensor] = None,
    embodiment_list: Optional[List[str]] = None,
) -> torch.Tensor:
    """GPU replacement for ``world_model.compute_new_pose``.

    Matches the original output dtype/device convention (float32, shape [B,1,K]).
    Action-only embodiments zero the pose; state-delta embodiments add on the
    shared prefix. Mixed-embodiment batches are supported.
    """
    device = pose.device
    p = pose[:, 0].float()
    a = action[:, 0].float()
    b_sz = p.shape[0]
    new_xyz = p[:, :3] + a[:, :3]
    new_ang = _mat_to_euler_xyz_gpu(
        torch.bmm(_euler_xyz_to_mat_gpu(a[:, 3:6]), _euler_xyz_to_mat_gpu(p[:, 3:6]))
    )
    new_grip = torch.clamp(p[:, 6:7] + a[:, 6:7], 0.0, 1.0)
    out = torch.cat([new_xyz, new_ang, new_grip], dim=-1)

    if embodiment_ids is not None and embodiment_list is not None:
        ids = embodiment_ids[:, 0].to(torch.long)
        action_only = torch.zeros(b_sz, dtype=torch.bool, device=device)
        state_delta = torch.zeros(b_sz, dtype=torch.bool, device=device)
        for b in range(b_sz):
            name = embodiment_list[int(ids[b].item())]
            if name == "franka_omron":
                action_only[b] = True
            elif name == "franka_omron_state_delta":
                state_delta[b] = True
        if action_only.any():
            out = out.clone()
            out[action_only] = 0.0
        if state_delta.any():
            k = min(p.shape[-1], a.shape[-1])
            full = torch.zeros((b_sz, max(k, out.shape[-1])), dtype=out.dtype, device=device)
            full[:, : out.shape[-1]] = out
            full[state_delta, :k] = p[state_delta, :k] + a[state_delta, :k]
            out = full
    return out[:, None]


class CachedAxialRoPE4D:
    """Cached 4D axial RoPE cos/sin tables for fixed RoboJEPA grids."""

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
        self.d_slab = d_h // 4
        omega = 1.0 / (
            10000.0
            ** (torch.arange(self.d_slab // 2, device=device, dtype=dtype) / (self.d_slab / 2.0))
        )

        def build_1d(pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            freq = torch.outer(pos.to(dtype), omega)
            return freq.cos().repeat(1, 2), freq.sin().repeat(1, 2)

        spatial_ids = torch.arange(self.tpf, device=device)
        _, hm, wm, vm = separate_positions(spatial_ids, gh, gw, gv)
        ch, sh = build_1d(hm)
        cw, sw = build_1d(wm)
        cv, sv = build_1d(vm)
        cos_frames = []
        sin_frames = []
        for t_abs in range(max_t_off + t_kv):
            cd, sd = build_1d(torch.full((self.tpf,), float(t_abs), device=device))
            c_vis = torch.cat([cd, ch, cw, cv], dim=-1)
            s_vis = torch.cat([sd, sh, sw, sv], dim=-1)
            cd_e, sd_e = build_1d(torch.full((extra,), float(t_abs), device=device))
            c_ext = torch.ones((extra, d_h), device=device, dtype=torch.float32)
            s_ext = torch.zeros((extra, d_h), device=device, dtype=torch.float32)
            c_ext[:, : self.d_slab] = cd_e
            s_ext[:, : self.d_slab] = sd_e
            cos_frames.append(torch.cat([c_vis, c_ext], dim=0))
            sin_frames.append(torch.cat([s_vis, s_ext], dim=0))
        self.cos_table = torch.stack(cos_frames, dim=0).to(dtype).contiguous()
        self.sin_table = torch.stack(sin_frames, dim=0).to(dtype).contiguous()

    @staticmethod
    def _apply_rot(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        y = x.view(*x.shape[:-1], -1, 2)
        y_rot = torch.stack((-y[..., 1], y[..., 0]), dim=-1).flatten(-2)
        return (x * cos) + (y_rot * sin)

    def apply_qk_full(self, q: torch.Tensor, k: torch.Tensor, t_off: int) -> Tuple[torch.Tensor, torch.Tensor]:
        c_k = self.cos_table[t_off : t_off + self.t_kv].reshape(1, 1, self.t_kv * self.tps, self.d_h)
        s_k = self.sin_table[t_off : t_off + self.t_kv].reshape(1, 1, self.t_kv * self.tps, self.d_h)
        c_q = self.cos_table[t_off + self.t_kv - 1 : t_off + self.t_kv].reshape(1, 1, self.tps, self.d_h)
        s_q = self.sin_table[t_off + self.t_kv - 1 : t_off + self.t_kv].reshape(1, 1, self.tps, self.d_h)
        return self._apply_rot(q, c_q, s_q), self._apply_rot(k, c_k, s_k)

    def apply_single(self, x: torch.Tensor, t_abs: int) -> torch.Tensor:
        c = self.cos_table[t_abs : t_abs + 1].reshape(1, 1, self.tps, self.d_h)
        s = self.sin_table[t_abs : t_abs + 1].reshape(1, 1, self.tps, self.d_h)
        return self._apply_rot(x, c, s)


def separate_positions(
    ids: torch.Tensor, gh: int = 15, gw: int = 20, gv: int = 2
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tpf = gh * gw * gv
    f_ids = ids // tpf
    rem = ids % tpf
    v_ids = rem // (gh * gw)
    rem2 = rem % (gh * gw)
    return f_ids, rem2 // gw, rem2 % gw, v_ids


class CachedRotate1D:
    """Generic position-indexed cached replacement for ``rotate_queries_or_keys``."""

    def __init__(self, max_pos: int = 32768) -> None:
        self.max_pos = max_pos
        self._tables: dict = {}

    def _table(self, d: int, dtype: torch.dtype, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (d, dtype, device)
        if key not in self._tables:
            omega = torch.arange(d // 2, dtype=dtype, device=device) / (d / 2.0)
            omega = 1.0 / (10000.0**omega)
            pos = torch.arange(self.max_pos, dtype=dtype, device=device)
            freq = torch.outer(pos, omega).to(dtype)
            cos = freq.cos().repeat(1, 2).contiguous()
            sin = freq.sin().repeat(1, 2).contiguous()
            self._tables[key] = (cos, sin)
        return self._tables[key]

    def rotate(self, x: torch.Tensor, pos: torch.Tensor, interleave: bool = False) -> torch.Tensor:
        d = x.size(-1)
        cos_t, sin_t = self._table(d, x.dtype, x.device)
        idx = pos.to(torch.long)
        if idx.numel() and int(idx.max().item()) >= self.max_pos:
            raise ValueError(f"position {int(idx.max())} exceeds cache max_pos={self.max_pos}")
        emb_cos = cos_t[idx]
        emb_sin = sin_t[idx]
        while emb_cos.ndim < x.ndim:
            emb_cos = emb_cos.unsqueeze(0)
            emb_sin = emb_sin.unsqueeze(0)
        y = x.unflatten(-1, (-1, 2))
        y1, y2 = y.unbind(dim=-1)
        y = torch.stack((-y2, y1), dim=-1).flatten(-2)
        return (x * emb_cos) + (y * emb_sin)
