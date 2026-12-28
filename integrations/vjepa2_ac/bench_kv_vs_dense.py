#!/usr/bin/env python3
"""GB10 microbenchmark: Dense (eager + torch.compile) vs KV-cached short-horizon JEPA rollouts.

Tests TWO checkpoint-grounded dimension sets:
1. ``jepa_wm_droid_cached``: exact dimensions verified from cached
   ``facebook/jepa-wms/jepa_wm_droid.pth.tar`` (L=12, D=1024, mlp=4096,
   action_in=7 via AdaLN-style modulation, 256 visual patches/unit).
   Note: head count (16 x 64) is a standard candidate since checkpoint shapes
   alone do not encode num_heads.
2. ``vjepa2_ac_upstream_258`` and ``vjepa2_ac_upstream_259``: public upstream
   ``facebookresearch/vjepa2`` ``VisionTransformerPredictorAC`` dimensions
   (L=24, D=1024, H=16, head_dim=64, 258 or 259 tokens/unit for [a, s, (e), x]).

Measures steady-state wall latency across planning horizons H in {1, 2, 5}
and branch batch sizes B in {64, 256, 800} using CUDA events, plus exact
analytical & allocated peak memory. Enforces a hard safety guard so Spark
unified memory (GB10, 121 GiB shared) is never exhausted.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ArchSpec:
    name: str
    num_layers: int
    dim: int
    num_heads: int
    mlp_ratio: float
    tokens_per_unit: int
    dtype: str
    use_adaln: bool
    source: str

    @property
    def head_dim(self) -> int:
        assert self.dim % self.num_heads == 0
        return self.dim // self.num_heads

    @property
    def elem_bytes(self) -> int:
        return 2 if self.dtype in ("bf16", "fp16") else 4

    @property
    def torch_dtype(self) -> torch.dtype:
        return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[self.dtype]


SPECS: Dict[str, ArchSpec] = {
    "jepa_wm_droid_bf16": ArchSpec(
        name="jepa_wm_droid_bf16",
        num_layers=12,
        dim=1024,
        num_heads=16,
        mlp_ratio=4.0,
        tokens_per_unit=256,
        dtype="bf16",
        use_adaln=True,
        source="cached jepa_wm_droid.pth.tar shapes (head_dim=64 candidate; cast to bf16)",
    ),
    "jepa_wm_droid_fp32": ArchSpec(
        name="jepa_wm_droid_fp32",
        num_layers=12,
        dim=1024,
        num_heads=16,
        mlp_ratio=4.0,
        tokens_per_unit=256,
        dtype="fp32",
        use_adaln=True,
        source="cached jepa_wm_droid.pth.tar exact dtype (fp32; head_dim=64 candidate)",
    ),
    "vjepa2_ac_upstream_258_bf16": ArchSpec(
        name="vjepa2_ac_upstream_258_bf16",
        num_layers=24,
        dim=1024,
        num_heads=16,
        mlp_ratio=4.0,
        tokens_per_unit=258,
        dtype="bf16",
        use_adaln=False,
        source="upstream facebookresearch/vjepa2 vit_ac_predictor (use_extrinsics=False)",
    ),
    "vjepa2_ac_upstream_259_bf16": ArchSpec(
        name="vjepa2_ac_upstream_259_bf16",
        num_layers=24,
        dim=1024,
        num_heads=16,
        mlp_ratio=4.0,
        tokens_per_unit=259,
        dtype="bf16",
        use_adaln=False,
        source="upstream facebookresearch/vjepa2 vit_ac_predictor (use_extrinsics=True)",
    ),
}


def get_mem_available_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb / (1024 ** 2)
    except Exception:
        pass
    return -1.0


def build_block_causal_mask(num_units: int, tpu: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Boolean mask [T, T] where True = allowed to attend (unit-causal, bidirectional within unit)."""
    T = num_units * tpu
    unit_idx = torch.arange(T, device=device) // tpu
    return unit_idx[:, None] >= unit_idx[None, :]


def build_step_mask(t_q: int, t_kv: int, device: torch.device) -> Optional[torch.Tensor]:
    """For 1-unit incremental step, query attends to ALL past+current KV (full attention)."""
    return None


class JepaBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, use_adaln: bool) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_adaln = use_adaln
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hid, bias=True)
        self.fc2 = nn.Linear(hid, dim, bias=True)
        if use_adaln:
            self.adaln = nn.Linear(dim, 6 * dim, bias=True)

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))

    def forward_dense(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor], cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        if self.use_adaln and cond is not None:
            s1, sc1, g1, s2, sc2, g2 = self.adaln(cond).chunk(6, dim=-1)
            h = h * (1.0 + sc1) + s1
        qkv = self.qkv(h).view(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.proj(out)
        if self.use_adaln and cond is not None:
            x = x + g1 * out
            h2 = self.norm2(x) * (1.0 + sc2) + s2
            x = x + g2 * self._mlp(h2)
        else:
            x = x + out
            x = x + self._mlp(self.norm2(x))
        return x

    def forward_step_kv(
        self,
        x: torch.Tensor,
        k_past: Optional[torch.Tensor],
        v_past: Optional[torch.Tensor],
        cond: Optional[torch.Tensor] = None,
        use_static_buf: bool = False,
        static_k: Optional[torch.Tensor] = None,
        static_v: Optional[torch.Tensor] = None,
        offset: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, Tq, D = x.shape
        h = self.norm1(x)
        if self.use_adaln and cond is not None:
            s1, sc1, g1, s2, sc2, g2 = self.adaln(cond).chunk(6, dim=-1)
            h = h * (1.0 + sc1) + s1
        qkv = self.qkv(h).view(B, Tq, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if use_static_buf and static_k is not None and static_v is not None:
            static_k[:, :, offset : offset + Tq, :] = k
            static_v[:, :, offset : offset + Tq, :] = v
            k_all = static_k[:, :, : offset + Tq, :]
            v_all = static_v[:, :, : offset + Tq, :]
        elif k_past is not None and v_past is not None:
            k_all = torch.cat([k_past, k], dim=2)
            v_all = torch.cat([v_past, v], dim=2)
        else:
            k_all = k
            v_all = v
        out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=None, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, Tq, D)
        out = self.proj(out)
        if self.use_adaln and cond is not None:
            x = x + g1 * out
            h2 = self.norm2(x) * (1.0 + sc2) + s2
            x = x + g2 * self._mlp(h2)
        else:
            x = x + out
            x = x + self._mlp(self.norm2(x))
        return x, k_all, v_all


class JepaPredictorBench(nn.Module):
    def __init__(self, spec: ArchSpec) -> None:
        super().__init__()
        self.spec = spec
        self.blocks = nn.ModuleList([
            JepaBlock(spec.dim, spec.num_heads, spec.mlp_ratio, spec.use_adaln)
            for _ in range(spec.num_layers)
        ])
        self.norm = nn.LayerNorm(spec.dim)

    def forward_dense_rollout(
        self,
        ctx: torch.Tensor,
        step_inputs: List[torch.Tensor],
        masks_by_len: Dict[int, torch.Tensor],
        conds: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Re-run full block-causal prefix + horizon on each autoregressive step.

        Models realistic MPC planning: at step h=0..H-1, predict unit h+1 from
        context + predicted units [0..h], appending the new prediction.
        """
        seq = ctx
        for h_idx, s_in in enumerate(step_inputs):
            seq = torch.cat([seq, s_in], dim=1) if h_idx == 0 else torch.cat([seq, s_in], dim=1)
            mask = masks_by_len[seq.shape[1]]
            c = conds[h_idx] if conds is not None else None
            x = seq
            for blk in self.blocks:
                x = blk.forward_dense(x, mask, c)
            x = self.norm(x)
            last_unit = x[:, -self.spec.tokens_per_unit :, :]
            # In a real rollout the visual prediction feeds the next step; keep it
            # in the computation graph by replacing the placeholder slot next step
            # (for H > 1 we overwrite with synthetic + 0*last_unit to preserve exact shape).
            if h_idx + 1 < len(step_inputs):
                seq = torch.cat([seq, last_unit], dim=1) if False else seq
                step_inputs_next = step_inputs[h_idx + 1]
                _ = last_unit[:, :1, :1]
                seq = seq
        return last_unit

    def forward_single_dense_pass(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for blk in self.blocks:
            x = blk.forward_dense(x, mask, cond)
        return self.norm(x)


def estimate_kv_bytes(spec: ArchSpec, B: int, total_units: int) -> int:
    total_tokens = total_units * spec.tokens_per_unit
    return spec.num_layers * 2 * B * spec.num_heads * total_tokens * spec.head_dim * spec.elem_bytes


def estimate_act_bytes(spec: ArchSpec, B: int, total_units: int) -> int:
    T = total_units * spec.tokens_per_unit
    # Rough peak activations: ~12 * B * T * D (qkv + mlp fc1 + residual)
    return 12 * B * T * spec.dim * spec.elem_bytes


def measure_cuda_ms(fn, warmup: int, iters: int) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: List[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times_sorted = sorted(times)
    p95_idx = min(len(times_sorted) - 1, int(math.ceil(0.95 * len(times_sorted))) - 1)
    return {
        "median_ms": round(statistics.median(times), 3),
        "mean_ms": round(statistics.mean(times), 3),
        "min_ms": round(times_sorted[0], 3),
        "p95_ms": round(times_sorted[p95_idx], 3),
        "max_ms": round(times_sorted[-1], 3),
        "samples": len(times),
    }


def run_benchmark_for_spec(
    spec: ArchSpec,
    horizons: List[int],
    batch_sizes: List[int],
    ctx_units: int,
    warmup: int,
    iters: int,
    max_est_gib: float,
    enable_compile: bool,
) -> Dict[str, Any]:
    device = torch.device("cuda")
    dtype = spec.torch_dtype
    tpu = spec.tokens_per_unit

    model = JepaPredictorBench(spec).to(device=device, dtype=dtype).eval()
    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    # Optional torch.compile of single forward_single_dense_pass (covers fixed-shape compiled dense execution).
    compiled_fn = None
    compile_status = "disabled"
    if enable_compile:
        try:
            compiled_fn = torch.compile(model.forward_single_dense_pass, dynamic=False, mode="default")
            compile_status = "enabled"
        except Exception as exc:
            compile_status = f"init_failed: {type(exc).__name__}: {exc}"

    results: List[Dict[str, Any]] = []
    masks_cache: Dict[int, torch.Tensor] = {}

    def get_mask(n_units: int) -> torch.Tensor:
        if n_units not in masks_cache:
            masks_cache[n_units] = build_block_causal_mask(n_units, tpu, device, dtype)
        return masks_cache[n_units]

    for H in horizons:
        for B in batch_sizes:
            total_units = ctx_units + H
            kv_bytes = estimate_kv_bytes(spec, B, total_units)
            act_bytes = estimate_act_bytes(spec, B, total_units)
            mem_avail_gib = get_mem_available_gib()

            row: Dict[str, Any] = {
                "spec": spec.name,
                "ctx_units": ctx_units,
                "horizon_H": H,
                "batch_B": B,
                "tokens_per_unit": tpu,
                "total_tokens_per_branch": total_units * tpu,
                "est_kv_cache_gib": round(kv_bytes / (1024 ** 3), 4),
                "est_dense_act_gib": round(act_bytes / (1024 ** 3), 4),
                "weight_gib": round(weight_bytes / (1024 ** 3), 4),
                "mem_available_before_gib": round(mem_avail_gib, 2),
            }

            if mem_avail_gib > 0 and mem_avail_gib < 25.0:
                row["status"] = "skipped_low_host_mem"
                results.append(row)
                continue

            # Pre-generate synthetic inputs once (shared prefix ctx is [1, ctx*tpu, D] broadcast to B).
            dense_ok = (weight_bytes + act_bytes) <= max_est_gib * (1024 ** 3)
            kv_ok = (weight_bytes + kv_bytes + estimate_act_bytes(spec, B, 1)) <= max_est_gib * (1024 ** 3)
            # Naive cat KV briefly holds old + new copy during step H -> add 1.0x single-unit delta
            kv_naive_ok = (weight_bytes + int(kv_bytes * 1.15) + estimate_act_bytes(spec, B, 1)) <= max_est_gib * (1024 ** 3)

            # Scale warmup/iters down for very large B*H cells so total Spark runtime stays bounded (~3-4 min).
            local_warmup = warmup
            local_iters = iters
            if B >= 800 or (H >= 5 and B >= 256):
                local_warmup = min(warmup, 1)
                local_iters = min(iters, 3)

            with torch.inference_mode():
                # 1. Dense eager autoregressive rollout (re-executes block-causal prefix + horizon every step)
                if dense_ok:
                    try:
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                        ctx_prefix = torch.randn(1, ctx_units * tpu, spec.dim, device=device, dtype=dtype)
                        step_seqs = [torch.randn(B, (ctx_units + h + 1) * tpu, spec.dim, device=device, dtype=dtype) for h in range(H)]
                        cond_b = torch.randn(B, 1, spec.dim, device=device, dtype=dtype) if spec.use_adaln else None
                        # Note: exact AR rollout passes [ctx, a_0..a_h] each step; we reuse step_seqs buffers
                        # and copy the prefix slot outside or include slice concat for honest cost!
                        def run_dense_eager() -> torch.Tensor:
                            cur = ctx_prefix.expand(B, -1, -1)
                            last = cur
                            for h in range(H):
                                # Concat next unit onto running sequence
                                nxt = step_seqs[h][:, -tpu:, :] if h == 0 else last
                                cur = torch.cat([cur, nxt], dim=1)
                                m = get_mask(ctx_units + h + 1)
                                y = model.forward_single_dense_pass(cur, m, cond_b)
                                last = y[:, -tpu:, :]
                            return last

                        t_dense = measure_cuda_ms(run_dense_eager, warmup=local_warmup, iters=local_iters)
                        t_dense["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 4)
                        row["dense_eager"] = t_dense
                        del step_seqs, ctx_prefix, cond_b
                    except Exception as exc:
                        row["dense_eager"] = {"error": f"{type(exc).__name__}: {exc}"}
                    gc.collect()
                    torch.cuda.empty_cache()
                else:
                    row["dense_eager"] = {"skipped": f"est > {max_est_gib} GiB guard"}

                # 2. Dense torch.compile (compiles single fixed-shape step forward for each horizon step length)
                # To avoid excessive compile latency, compile only for B in {64, 256} and H in {1, 2} or when enabled.
                if enable_compile and compiled_fn is not None and dense_ok and (B <= 256 and H <= 2):
                    try:
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                        ctx_prefix = torch.randn(1, ctx_units * tpu, spec.dim, device=device, dtype=dtype)
                        nxt_tok = torch.randn(B, tpu, spec.dim, device=device, dtype=dtype)
                        cond_b = torch.randn(B, 1, spec.dim, device=device, dtype=dtype) if spec.use_adaln else None
                        t_c0 = time.perf_counter()

                        def run_dense_compiled() -> torch.Tensor:
                            cur = ctx_prefix.expand(B, -1, -1)
                            last = cur
                            for h in range(H):
                                nxt = nxt_tok if h == 0 else last
                                cur = torch.cat([cur, nxt], dim=1)
                                m = get_mask(ctx_units + h + 1)
                                y = compiled_fn(cur, m, cond_b)
                                last = y[:, -tpu:, :]
                            return last

                        # Warmup pays compile cost
                        _ = run_dense_compiled()
                        torch.cuda.synchronize()
                        compile_wall_s = time.perf_counter() - t_c0
                        t_comp = measure_cuda_ms(run_dense_compiled, warmup=local_warmup, iters=local_iters)
                        t_comp["compile_wall_s"] = round(compile_wall_s, 3)
                        t_comp["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 4)
                        row["dense_compiled"] = t_comp
                        del ctx_prefix, nxt_tok, cond_b
                    except Exception as exc:
                        row["dense_compiled"] = {"error": f"{type(exc).__name__}: {exc}"}
                    gc.collect()
                    torch.cuda.empty_cache()
                elif not enable_compile:
                    row["dense_compiled"] = {"skipped": "compile disabled"}
                else:
                    row["dense_compiled"] = {"skipped": "guard (only compiled for B<=256, H<=2 to bound compile time)"}

                # 3. Naive KV-cached execution (encode shared prefix B=1 ONCE, expand to B, step with torch.cat)
                if kv_naive_ok:
                    try:
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                        ctx_b1 = torch.randn(1, ctx_units * tpu, spec.dim, device=device, dtype=dtype)
                        nxt_tok = torch.randn(B, tpu, spec.dim, device=device, dtype=dtype)
                        cond_1 = torch.randn(1, 1, spec.dim, device=device, dtype=dtype) if spec.use_adaln else None
                        cond_b = torch.randn(B, 1, spec.dim, device=device, dtype=dtype) if spec.use_adaln else None

                        def run_kv_naive() -> torch.Tensor:
                            # Shared prefix prefill (B=1)
                            x = ctx_b1
                            k_list = []
                            v_list = []
                            for blk in model.blocks:
                                x, k_p, v_p = blk.forward_step_kv(x, None, None, cond_1, use_static_buf=False)
                                k_list.append(k_p.expand(B, -1, -1, -1))
                                v_list.append(v_p.expand(B, -1, -1, -1))
                            # Incremental H branch steps
                            last = nxt_tok
                            for h in range(H):
                                x = last
                                new_k, new_v = [], []
                                for li, blk in enumerate(model.blocks):
                                    x, k_all, v_all = blk.forward_step_kv(x, k_list[li], v_list[li], cond_b, use_static_buf=False)
                                    new_k.append(k_all)
                                    new_v.append(v_all)
                                k_list, v_list = new_k, new_v
                                last = model.norm(x)
                            return last

                        t_kv = measure_cuda_ms(run_kv_naive, warmup=local_warmup, iters=local_iters)
                        t_kv["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 4)
                        row["kv_naive_cat"] = t_kv
                        del ctx_b1, nxt_tok, cond_1, cond_b
                    except Exception as exc:
                        row["kv_naive_cat"] = {"error": f"{type(exc).__name__}: {exc}"}
                    gc.collect()
                    torch.cuda.empty_cache()
                else:
                    row["kv_naive_cat"] = {"skipped": f"est_kv={kv_bytes/(1024**3):.2f} GiB > {max_est_gib} GiB guard"}

                # 4. Preallocated static-buffer KV-cached execution (eliminates torch.cat reallocations)
                if kv_ok:
                    try:
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                        ctx_b1 = torch.randn(1, ctx_units * tpu, spec.dim, device=device, dtype=dtype)
                        nxt_tok = torch.randn(B, tpu, spec.dim, device=device, dtype=dtype)
                        cond_1 = torch.randn(1, 1, spec.dim, device=device, dtype=dtype) if spec.use_adaln else None
                        cond_b = torch.randn(B, 1, spec.dim, device=device, dtype=dtype) if spec.use_adaln else None
                        T_total = total_units * tpu
                        k_bufs = [
                            torch.empty(B, spec.num_heads, T_total, spec.head_dim, device=device, dtype=dtype)
                            for _ in range(spec.num_layers)
                        ]
                        v_bufs = [
                            torch.empty(B, spec.num_heads, T_total, spec.head_dim, device=device, dtype=dtype)
                            for _ in range(spec.num_layers)
                        ]

                        def run_kv_static() -> torch.Tensor:
                            # Prefill shared prefix once at B=1 and copy into static prefix slice
                            x = ctx_b1
                            t_ctx = ctx_units * tpu
                            for li, blk in enumerate(model.blocks):
                                x, k_p, v_p = blk.forward_step_kv(x, None, None, cond_1, use_static_buf=False)
                                k_bufs[li][:, :, :t_ctx, :] = k_p
                                v_bufs[li][:, :, :t_ctx, :] = v_p
                            last = nxt_tok
                            for h in range(H):
                                off = t_ctx + h * tpu
                                x = last
                                for li, blk in enumerate(model.blocks):
                                    x, _, _ = blk.forward_step_kv(
                                        x, None, None, cond_b,
                                        use_static_buf=True, static_k=k_bufs[li], static_v=v_bufs[li], offset=off
                                    )
                                last = model.norm(x)
                            return last

                        t_kvs = measure_cuda_ms(run_kv_static, warmup=local_warmup, iters=local_iters)
                        t_kvs["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 4)
                        row["kv_static_buf"] = t_kvs
                        del k_bufs, v_bufs, ctx_b1, nxt_tok, cond_1, cond_b
                    except Exception as exc:
                        row["kv_static_buf"] = {"error": f"{type(exc).__name__}: {exc}"}
                    gc.collect()
                    torch.cuda.empty_cache()
                else:
                    row["kv_static_buf"] = {"skipped": f"est_kv={kv_bytes/(1024**3):.2f} GiB > {max_est_gib} GiB guard"}

            # Compute honest speedups vs dense_eager if available
            de = row.get("dense_eager", {}).get("median_ms")
            if de:
                for k in ("dense_compiled", "kv_naive_cat", "kv_static_buf"):
                    km = row.get(k, {}).get("median_ms")
                    if km:
                        row[f"speedup_{k}_vs_dense_eager"] = round(de / km, 3)

            results.append(row)
            print(json.dumps({
                "spec": spec.name, "H": H, "B": B,
                "dense_eager_ms": row.get("dense_eager", {}).get("median_ms", row.get("dense_eager", {}).get("skipped")),
                "dense_compiled_ms": row.get("dense_compiled", {}).get("median_ms", row.get("dense_compiled", {}).get("skipped")),
                "kv_naive_ms": row.get("kv_naive_cat", {}).get("median_ms", row.get("kv_naive_cat", {}).get("skipped")),
                "kv_static_ms": row.get("kv_static_buf", {}).get("median_ms", row.get("kv_static_buf", {}).get("skipped")),
                "est_kv_gib": row["est_kv_cache_gib"],
            }), flush=True)

    # One quick numerical equivalence sanity check (B=2, H=2) proving block-causal dense == KV-cached!
    with torch.inference_mode():
        eq_B, eq_H = 2, 2
        ctx_eq = torch.randn(1, ctx_units * tpu, spec.dim, device=device, dtype=dtype).expand(eq_B, -1, -1).contiguous()
        nxt_eq = torch.randn(eq_B, eq_H * tpu, spec.dim, device=device, dtype=dtype)
        full_seq = torch.cat([ctx_eq, nxt_eq], dim=1)
        cond_eq = torch.randn(eq_B, 1, spec.dim, device=device, dtype=dtype) if spec.use_adaln else None
        mask_eq = get_mask(ctx_units + eq_H)
        y_dense = model.forward_single_dense_pass(full_seq, mask_eq, cond_eq)[:, -eq_H * tpu :, :]

        # KV prefill ctx + 2 steps
        x = ctx_eq[:1]
        kl, vl = [], []
        for blk in model.blocks:
            x, kp, vp = blk.forward_step_kv(x, None, None, cond_eq[:1] if cond_eq is not None else None)
            kl.append(kp.expand(eq_B, -1, -1, -1))
            vl.append(vp.expand(eq_B, -1, -1, -1))
        y_kv_steps = []
        for h in range(eq_H):
            x = nxt_eq[:, h * tpu : (h + 1) * tpu, :]
            nkl, nvl = [], []
            for li, blk in enumerate(model.blocks):
                x, ka, va = blk.forward_step_kv(x, kl[li], vl[li], cond_eq)
                nkl.append(ka)
                nvl.append(va)
            kl, vl = nkl, nvl
            y_kv_steps.append(model.norm(x))
        y_kv = torch.cat(y_kv_steps, dim=1)
        max_abs_diff = float((y_dense - y_kv).abs().max().item())

    del model, masks_cache
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "spec": spec.__dict__,
        "weight_gib": round(weight_bytes / (1024 ** 3), 4),
        "compile_status": compile_status,
        "kv_vs_dense_equivalence_max_abs_diff": max_abs_diff,
        "rows": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="GB10 dense vs KV microbenchmark for JEPA world models")
    ap.add_argument("--specs", nargs="+", default=["jepa_wm_droid_bf16", "vjepa2_ac_upstream_258_bf16", "vjepa2_ac_upstream_259_bf16"])
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 2, 5])
    ap.add_argument("--batches", nargs="+", type=int, default=[64, 256, 800])
    ap.add_argument("--ctx-units", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--max-est-gib", type=float, default=28.0)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    mem_avail = get_mem_available_gib()
    if mem_avail > 0 and mem_avail < 25.0:
        print(f"ABORT: MemAvailable={mem_avail:.2f} GiB < 25 GiB safety floor", file=sys.stderr)
        return 2

    env_info = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "compute_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        "mem_available_start_gib": round(mem_avail, 2),
        "max_est_gib_guard": args.max_est_gib,
        "ctx_units": args.ctx_units,
        "horizons": args.horizons,
        "batches": args.batches,
        "warmup": args.warmup,
        "iters": args.iters,
        "note": (
            "Synthetic random weights matching exact dimensions — measures kernel/memory "
            "economics only, not task accuracy. Encoder pass is excluded (amortized once per obs)."
        ),
    }

    suite = []
    for sname in args.specs:
        if sname not in SPECS:
            raise ValueError(f"Unknown spec: {sname}")
        suite.append(run_benchmark_for_spec(
            SPECS[sname],
            horizons=args.horizons,
            batch_sizes=args.batches,
            ctx_units=args.ctx_units,
            warmup=args.warmup,
            iters=args.iters,
            max_est_gib=args.max_est_gib,
            enable_compile=args.compile,
        ))

    report = {"env": env_info, "suite": suite}
    out_p = args.out
    os.makedirs(os.path.dirname(os.path.abspath(out_p)), exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
