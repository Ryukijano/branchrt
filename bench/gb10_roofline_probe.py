#!/usr/bin/env python3
"""BranchRT Gate-0 GB10 Roofline & KV-Cache Overhead Probe.

Measures on NVIDIA GB10 (sm_121) using warmup + CUDA-event median/IQR timing
(no ncu dependency; safe when perf_event_paranoid=4):
  (a) STREAM-like copy / scale / triad / clone BW across 8 MiB (L2 ctrl) and 64 MiB - 1 GiB
  (b) Dense GEMM TFLOPS for FP32 (IEEE), TF32, BF16, FP16 across peak + RoboJEPA shapes
  (c) KV-cache full ring-roll gather vs torch.cat roll vs single-slot append vs eager repeat()
      on fp16 22M and 1B shapes sized safely inside GB10 unified-memory headroom (>=25 GiB free)
  (d) compute_new_pose CPU scipy-sync proxy vs vectorized GPU SO(3) math (exact parity check)

Outputs JSON to --out (default: gb10_roofline_results.json).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch

MIN_FREE_GIB = 25.0


def mem_available_gib() -> float:
    """Read Linux MemAvailable (preferred on GB10 unified memory) with CUDA fallback."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except OSError:
        pass
    free_b, _ = torch.cuda.mem_get_info()
    return free_b / (1024.0**3)


def run_cmd(cmd: List[str]) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=10)
        return out.strip()
    except Exception as exc:  # pragma: no cover - diagnostic only
        return f"ERROR: {exc}"


def summarize_ms(samples_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    p10, p25, p50, p75, p90 = np.percentile(arr, [10, 25, 50, 75, 90])
    return {
        "n": int(arr.size),
        "median_ms": float(p50),
        "iqr_ms": float(p75 - p25),
        "p10_ms": float(p10),
        "p25_ms": float(p25),
        "p75_ms": float(p75),
        "p90_ms": float(p90),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "mean_ms": float(arr.mean()),
    }


def time_cuda_events(
    fn: Callable[[], Any],
    warmup: int = 10,
    iters: int = 30,
    per_iter_cleanup: Callable[[Any], None] | None = None,
) -> Dict[str, float]:
    """Time GPU execution using CUDA events with per-iteration synchronization for clean IQR."""
    for _ in range(warmup):
        out = fn()
        if per_iter_cleanup is not None:
            per_iter_cleanup(out)
        else:
            del out
    torch.cuda.synchronize()

    samples_ms: List[float] = []
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start_ev.record()
        out = fn()
        end_ev.record()
        torch.cuda.synchronize()
        samples_ms.append(float(start_ev.elapsed_time(end_ev)))
        if per_iter_cleanup is not None:
            per_iter_cleanup(out)
        else:
            del out
    return summarize_ms(samples_ms)


def time_wall_synced(
    fn: Callable[[], Any],
    warmup: int = 5,
    iters: int = 20,
) -> Dict[str, float]:
    """Time host+device end-to-end latency with explicit cuda.synchronize()."""
    for _ in range(warmup):
        out = fn()
        del out
    torch.cuda.synchronize()

    samples_ms: List[float] = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        samples_ms.append((t1 - t0) * 1000.0)
        del out
    return summarize_ms(samples_ms)


def check_headroom(projected_gib: float, label: str) -> Tuple[bool, float]:
    avail = mem_available_gib()
    ok = (avail - projected_gib) >= MIN_FREE_GIB
    if not ok:
        print(
            f"[SKIP] {label}: MemAvailable={avail:.2f} GiB, projected={projected_gib:.2f} GiB "
            f"(would drop below {MIN_FREE_GIB:.1f} GiB floor)",
            flush=True,
        )
    return ok, avail


def bench_env() -> Dict[str, Any]:
    props = torch.cuda.get_device_properties(0)
    nvidia_smi = run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,temperature.gpu,power.draw,clocks.sm,clocks.mem,memory.total",
            "--format=csv",
        ]
    )
    nvcc_ver = run_cmd(["/usr/local/cuda/bin/nvcc", "--version"])
    if nvcc_ver.startswith("ERROR"):
        nvcc_ver = run_cmd(["nvcc", "--version"])
    perf_paranoid = run_cmd(["cat", "/proc/sys/kernel/perf_event_paranoid"])
    free_mem = run_cmd(["free", "-h"])
    return {
        "hostname": platform.node(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "multi_processor_count": int(props.multi_processor_count),
        "l2_cache_bytes": int(props.L2_cache_size),
        "total_memory_gib": round(props.total_memory / (1024.0**3), 3),
        "mem_available_gib": round(mem_available_gib(), 3),
        "perf_event_paranoid": perf_paranoid,
        "nvidia_smi": nvidia_smi,
        "nvcc_version": nvcc_ver,
        "free_h": free_mem,
    }


def gpu_clock_warmup() -> Dict[str, Any]:
    """Brief BF16 GEMM spin to lift GB10 out of idle 208 MHz P-state before timing."""
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    for _ in range(30):
        _ = torch.matmul(a, b)
    torch.cuda.synchronize()
    smi = run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem",
            "--format=csv",
        ]
    )
    del a, b
    torch.cuda.empty_cache()
    return {"post_warmup_nvidia_smi": smi}


def bench_stream_bw() -> List[Dict[str, Any]]:
    """STREAM-like copy / scale / triad / clone bandwidth across L2 control and DRAM sizes."""
    # 8 MiB is an L2-resident control (GB10 L2 = 24 MiB); 64 MiB - 1 GiB exceed L2 cleanly.
    sizes_mib = [8, 64, 256, 512, 1024]
    dtypes = [("fp16", torch.float16), ("fp32", torch.float32)]
    results: List[Dict[str, Any]] = []

    for dtype_name, dtype in dtypes:
        elem_bytes = torch.empty((), dtype=dtype).element_size()
        for size_mib in sizes_mib:
            # triad allocates 3 tensors (a, b, c)
            projected_gib = (3.0 * size_mib) / 1024.0
            ok, avail = check_headroom(projected_gib, f"stream_{dtype_name}_{size_mib}MiB")
            if not ok:
                results.append({"dtype": dtype_name, "size_mib": size_mib, "skipped": True, "mem_avail_gib": avail})
                continue

            n_elems = (size_mib * 1024 * 1024) // elem_bytes
            n_bytes = n_elems * elem_bytes
            a = torch.randn(n_elems, device="cuda", dtype=dtype)
            b = torch.randn(n_elems, device="cuda", dtype=dtype)
            c = torch.empty(n_elems, device="cuda", dtype=dtype)
            scalar = 1.25
            iters = 40 if size_mib <= 256 else 25
            warmup = 10

            # 1) Copy: c.copy_(a)  => 1 read + 1 write = 2 * n_bytes
            t_copy = time_cuda_events(lambda: c.copy_(a), warmup=warmup, iters=iters)
            # 2) Scale: torch.mul(a, scalar, out=c) => 1 read + 1 write = 2 * n_bytes
            t_scale = time_cuda_events(lambda: torch.mul(a, scalar, out=c), warmup=warmup, iters=iters)
            # 3) Triad: c = a + scalar * b (preallocated out) => 2 reads + 1 write = 3 * n_bytes
            t_triad = time_cuda_events(lambda: torch.add(a, b, alpha=scalar, out=c), warmup=warmup, iters=iters)
            # 4) Clone: allocates new tensor + copy => 2 * n_bytes
            t_clone = time_cuda_events(lambda: a.clone(), warmup=warmup, iters=iters)

            row = {
                "dtype": dtype_name,
                "size_mib": size_mib,
                "size_bytes": n_bytes,
                "l2_resident_approx": size_mib <= 16,
                "copy": {
                    **t_copy,
                    "bytes_moved": 2 * n_bytes,
                    "bw_gb_s": (2 * n_bytes) / 1e9 / (t_copy["median_ms"] / 1e3),
                    "bw_gib_s": (2 * n_bytes) / (1024.0**3) / (t_copy["median_ms"] / 1e3),
                },
                "scale": {
                    **t_scale,
                    "bytes_moved": 2 * n_bytes,
                    "bw_gb_s": (2 * n_bytes) / 1e9 / (t_scale["median_ms"] / 1e3),
                },
                "triad": {
                    **t_triad,
                    "bytes_moved": 3 * n_bytes,
                    "bw_gb_s": (3 * n_bytes) / 1e9 / (t_triad["median_ms"] / 1e3),
                    "bw_gib_s": (3 * n_bytes) / (1024.0**3) / (t_triad["median_ms"] / 1e3),
                },
                "clone": {
                    **t_clone,
                    "bytes_moved": 2 * n_bytes,
                    "bw_gb_s": (2 * n_bytes) / 1e9 / (t_clone["median_ms"] / 1e3),
                },
            }
            print(
                f"[STREAM] {dtype_name} {size_mib:4d} MiB | "
                f"copy={row['copy']['bw_gb_s']:6.1f} GB/s | "
                f"scale={row['scale']['bw_gb_s']:6.1f} GB/s | "
                f"triad={row['triad']['bw_gb_s']:6.1f} GB/s | "
                f"clone={row['clone']['bw_gb_s']:6.1f} GB/s",
                flush=True,
            )
            results.append(row)
            del a, b, c
            torch.cuda.empty_cache()
    return results


def set_fp32_mode(use_tf32: bool) -> None:
    """Explicitly configure IEEE FP32 vs TF32 on PyTorch 2.x (incl. 2.11)."""
    torch.backends.cuda.matmul.allow_tf32 = use_tf32
    torch.backends.cudnn.allow_tf32 = use_tf32
    torch.set_float32_matmul_precision("high" if use_tf32 else "highest")
    # PyTorch 2.9+ optional fine-grained knob
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        try:
            torch.backends.cuda.matmul.fp32_precision = "tf32" if use_tf32 else "ieee"
        except Exception:
            pass


def bench_gemm() -> List[Dict[str, Any]]:
    """Dense GEMM TFLOPS for FP32 (IEEE), TF32, BF16, FP16 on peak + RoboJEPA shapes."""
    # (label, M, K, N, note)
    shapes = [
        ("peak_4096sq", 4096, 4096, 4096, "hardware ceiling probe"),
        ("peak_8192sq", 8192, 8192, 8192, "hardware ceiling probe (large M=N=K)"),
        ("rj22m_B16_fc1", 16 * 602, 512, 2048, "RoboJEPA 22M B=16 M=9632 fc1"),
        ("rj22m_B16_fc2", 16 * 602, 2048, 512, "RoboJEPA 22M B=16 M=9632 fc2"),
        ("rj22m_B16_qkv", 16 * 602, 512, 1536, "RoboJEPA 22M B=16 M=9632 qkv"),
        ("rj22m_B64_fc1", 64 * 602, 512, 2048, "RoboJEPA 22M B=64 M=38528 fc1"),
        ("rj22m_B64_fc2", 64 * 602, 2048, 512, "RoboJEPA 22M B=64 M=38528 fc2"),
        ("rj22m_B64_qkv", 64 * 602, 512, 1536, "RoboJEPA 22M B=64 M=38528 qkv"),
        ("rj22m_B64_proj", 64 * 602, 512, 512, "RoboJEPA 22M B=64 M=38528 attn_proj"),
        ("rj22m_B64_out", 64 * 602, 512, 1664, "RoboJEPA 22M B=64 M=38528 out_proj"),
        ("rj22m_B128_fc1", 128 * 602, 512, 2048, "RoboJEPA 22M B=128 M=77056 fc1"),
        ("rj22m_B128_fc2", 128 * 602, 2048, 512, "RoboJEPA 22M B=128 M=77056 fc2"),
        ("rj22m_B128_qkv", 128 * 602, 512, 1536, "RoboJEPA 22M B=128 M=77056 qkv"),
        ("rj1b_proxy_B16_fc1", 16 * 602, 1536, 6144, "RoboJEPA 1B-width proxy B=16 (inferred dim)"),
    ]
    modes = [
        ("fp32_ieee", torch.float32, False),
        ("tf32", torch.float32, True),
        ("bf16", torch.bfloat16, False),
        ("fp16", torch.float16, False),
    ]
    results: List[Dict[str, Any]] = []

    for mode_name, dtype, use_tf32 in modes:
        if dtype == torch.float32:
            set_fp32_mode(use_tf32)
        elem_b = torch.empty((), dtype=dtype).element_size()

        for label, M, K, N, note in shapes:
            projected_gib = elem_b * (M * K + K * N + M * N) / (1024.0**3)
            ok, avail = check_headroom(projected_gib * 1.25, f"gemm_{mode_name}_{label}")
            if not ok:
                results.append({"mode": mode_name, "label": label, "skipped": True, "mem_avail_gib": avail})
                continue

            a = torch.randn(M, K, device="cuda", dtype=dtype)
            b = torch.randn(K, N, device="cuda", dtype=dtype)
            out_buf = torch.empty(M, N, device="cuda", dtype=dtype)

            flops = 2.0 * M * K * N
            bytes_io = float(elem_b * (M * K + K * N + M * N))
            ai = flops / bytes_io

            # Keep total runtime brisk on slow IEEE FP32 8192sq (~45 ms/iter -> 10 iters = 0.45 s)
            if mode_name == "fp32_ieee" and label == "peak_8192sq":
                warmup, iters = 3, 10
            else:
                warmup, iters = 8, 25

            timing = time_cuda_events(lambda: torch.mm(a, b, out=out_buf), warmup=warmup, iters=iters)
            tflops = flops / (timing["median_ms"] * 1e-3) / 1e12
            row = {
                "mode": mode_name,
                "label": label,
                "note": note,
                "M": M,
                "K": K,
                "N": N,
                "elem_bytes": elem_b,
                "gflops": flops / 1e9,
                "bytes_io_mb": bytes_io / 1e6,
                "arith_intensity_flop_per_byte": ai,
                **timing,
                "tflops": tflops,
            }
            print(
                f"[GEMM] {mode_name:9s} {label:20s} AI={ai:6.1f} | "
                f"med={timing['median_ms']:7.3f} ms (IQR={timing['iqr_ms']:5.3f}) | "
                f"{tflops:6.2f} TFLOPS",
                flush=True,
            )
            results.append(row)
            del a, b, out_buf
        torch.cuda.empty_cache()

    # Restore clean IEEE default
    set_fp32_mode(False)
    return results


def _measure_kv_op(
    name: str,
    setup_fn: Callable[[], Any],
    op_fn: Callable[[Any], Any],
    warmup: int,
    iters: int,
) -> Dict[str, Any]:
    """Measure latency + peak transient bytes for a KV cache operation."""
    state = setup_fn()
    # Warmup
    for _ in range(warmup):
        out = op_fn(state)
        del out
    torch.cuda.synchronize()
    base_alloc = torch.cuda.memory_allocated()
    base_resv = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()

    samples_ms: List[float] = []
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start_ev.record()
        out = op_fn(state)
        end_ev.record()
        torch.cuda.synchronize()
        samples_ms.append(float(start_ev.elapsed_time(end_ev)))
        del out

    peak_alloc = torch.cuda.max_memory_allocated()
    peak_resv = torch.cuda.max_memory_reserved()
    stats = summarize_ms(samples_ms)
    res = {
        "op": name,
        **stats,
        "base_alloc_bytes": int(base_alloc),
        "peak_alloc_bytes": int(peak_alloc),
        "transient_alloc_bytes": int(max(0, peak_alloc - base_alloc)),
        "base_resv_bytes": int(base_resv),
        "peak_resv_bytes": int(peak_resv),
        "transient_resv_bytes": int(max(0, peak_resv - base_resv)),
    }
    del state
    gc.collect()
    torch.cuda.empty_cache()
    return res


def bench_kv_cache() -> List[Dict[str, Any]]:
    """Compare full ring-roll gather vs torch.cat roll vs single-slot append vs eager repeat().

    Shapes match RoboJEPA fp16 KV caches: [B, Hkv=4, T=8, S=602, D=128], K+V paired.
    - 22M (inferred L=7): 0.0643 GiB/cand
    - 1B  (measured L=40): 0.3674 GiB/cand
    All configs check MemAvailable headroom >= 25 GiB before allocating.
    """
    Hkv, T, S, D = 4, 8, 602, 128
    ctx_frames = 2  # closed_loop_context_len = 2
    elem_b = 2  # fp16
    per_layer_per_cand_bytes = 2 * Hkv * T * S * D * elem_b  # K + V

    configs = [
        # (name, L, B, mode) — mode="full_layers" allocates all L layers; "per_layer_scaled" allocates 1 layer
        ("rj22m_L7_B128_full", 7, 128, "full_layers"),
        ("rj22m_L7_B256_full", 7, 256, "full_layers"),
        ("rj22m_L7_B512_1layer_scaled", 7, 512, "per_layer_scaled"),
        ("rj1b_L40_B32_full", 40, 32, "full_layers"),
        ("rj1b_L40_B64_full", 40, 64, "full_layers"),
        ("rj1b_L40_B128_1layer_scaled", 40, 128, "per_layer_scaled"),
    ]
    results: List[Dict[str, Any]] = []

    for name, L, B, mode in configs:
        kv_alloc_layers = L if mode == "full_layers" else 1
        total_kv_bytes = L * B * per_layer_per_cand_bytes
        active_kv_bytes = kv_alloc_layers * B * per_layer_per_cand_bytes
        # Worst-case live footprint for roll_index / torch.cat: 2x active KV + new_kv (1/T) + safety
        projected_gib = (2.15 * active_kv_bytes) / (1024.0**3)
        ok, avail = check_headroom(projected_gib, f"kv_{name}")
        if not ok:
            results.append(
                {
                    "config": name,
                    "L": L,
                    "B": B,
                    "mode": mode,
                    "skipped": True,
                    "projected_gib": round(projected_gib, 3),
                    "mem_avail_gib": round(avail, 3),
                }
            )
            continue

        scale_factor = float(L) if mode == "per_layer_scaled" else 1.0
        warmup = 4 if active_kv_bytes > 4 * 1024**3 else 8
        iters = 10 if active_kv_bytes > 8 * 1024**3 else 20

        # Precompute static shapes note
        slot_bytes_rw = 2.0 * total_kv_bytes / T  # write 1/T (K+V) + read new_kv (1/T)
        full_roll_bytes_rw = 2.0 * total_kv_bytes  # read full KV + write full KV

        def make_state() -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], torch.Tensor, torch.Tensor]:
            keys = [torch.randn(B, Hkv, T, S, D, device="cuda", dtype=torch.float16) for _ in range(kv_alloc_layers)]
            vals = [torch.randn(B, Hkv, T, S, D, device="cuda", dtype=torch.float16) for _ in range(kv_alloc_layers)]
            new_k = [torch.randn(B, Hkv, 1, S, D, device="cuda", dtype=torch.float16) for _ in range(kv_alloc_layers)]
            new_v = [torch.randn(B, Hkv, 1, S, D, device="cuda", dtype=torch.float16) for _ in range(kv_alloc_layers)]
            roll_idx = torch.arange(1, T + 1, device="cuda", dtype=torch.long) % T
            ptr = torch.tensor([T - 1], device="cuda", dtype=torch.long)
            return keys, vals, new_k, new_v, roll_idx, ptr

        # 1) Full ring-roll gather (modules.py:875-885 exact pattern: creates new full KV while old pinned)
        def op_roll_gather(st: Any) -> List[torch.Tensor]:
            keys, vals, new_k, new_v, roll_idx, _ = st
            outs = []
            for l_idx in range(kv_alloc_layers):
                rk = keys[l_idx][:, :, roll_idx]
                rv = vals[l_idx][:, :, roll_idx]
                rk[:, :, T - 1 : T].copy_(new_k[l_idx])
                rv[:, :, T - 1 : T].copy_(new_v[l_idx])
                outs.append(rk)
                outs.append(rv)
            return outs

        # 2) torch.cat roll (modules.py:837-847 / update_functional pattern)
        def op_cat_roll(st: Any) -> List[torch.Tensor]:
            keys, vals, new_k, new_v, _, _ = st
            outs = []
            for l_idx in range(kv_alloc_layers):
                rk = torch.cat([keys[l_idx][:, :, 1:], new_k[l_idx]], dim=2)
                rv = torch.cat([vals[l_idx][:, :, 1:], new_v[l_idx]], dim=2)
                outs.append(rk)
                outs.append(rv)
            return outs

        # 3) Single-slot in-place ring write (slice copy_, zero extra KV allocation)
        def op_slot_slice(st: Any) -> None:
            keys, vals, new_k, new_v, _, _ = st
            slot = T - 1
            for l_idx in range(kv_alloc_layers):
                keys[l_idx][:, :, slot : slot + 1].copy_(new_k[l_idx])
                vals[l_idx][:, :, slot : slot + 1].copy_(new_v[l_idx])

        # 4) Single-slot indexed append (index_copy_ on dim=2 — indirect ring cursor proxy)
        def op_slot_index_copy(st: Any) -> None:
            keys, vals, new_k, new_v, _, ptr = st
            for l_idx in range(kv_alloc_layers):
                keys[l_idx].index_copy_(2, ptr, new_k[l_idx])
                vals[l_idx].index_copy_(2, ptr, new_v[l_idx])

        # 5) Eager repeat(B) from batch-1 cache (world_model.py:290-291 full K/V repeat)
        def make_repeat_state() -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
            k1 = [torch.randn(1, Hkv, T, S, D, device="cuda", dtype=torch.float16) for _ in range(kv_alloc_layers)]
            v1 = [torch.randn(1, Hkv, T, S, D, device="cuda", dtype=torch.float16) for _ in range(kv_alloc_layers)]
            return k1, v1

        def op_eager_repeat(st: Any) -> List[torch.Tensor]:
            k1, v1 = st
            outs = []
            for l_idx in range(kv_alloc_layers):
                outs.append(k1[l_idx].repeat(B, 1, 1, 1, 1))
                outs.append(v1[l_idx].repeat(B, 1, 1, 1, 1))
            return outs

        # 6) Eager repeat(B) only for context prefix (ctx=2) — measures exact redundant prefix copy cost
        def make_prefix_state() -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
            k1 = [torch.randn(1, Hkv, ctx_frames, S, D, device="cuda", dtype=torch.float16) for _ in range(kv_alloc_layers)]
            v1 = [torch.randn(1, Hkv, ctx_frames, S, D, device="cuda", dtype=torch.float16) for _ in range(kv_alloc_layers)]
            return k1, v1

        def op_prefix_repeat(st: Any) -> List[torch.Tensor]:
            k1, v1 = st
            outs = []
            for l_idx in range(kv_alloc_layers):
                outs.append(k1[l_idx].repeat(B, 1, 1, 1, 1))
                outs.append(v1[l_idx].repeat(B, 1, 1, 1, 1))
            return outs

        r_roll = _measure_kv_op("full_ring_roll_gather", make_state, op_roll_gather, warmup, iters)
        r_cat = _measure_kv_op("torch_cat_roll", make_state, op_cat_roll, warmup, iters)
        r_slot = _measure_kv_op("single_slot_slice_copy", make_state, op_slot_slice, warmup, iters)
        r_idx = _measure_kv_op("single_slot_index_copy", make_state, op_slot_index_copy, warmup, iters)
        r_rep = _measure_kv_op("eager_repeat_full_T8", make_repeat_state, op_eager_repeat, warmup, iters)
        r_pref = _measure_kv_op("eager_repeat_prefix_ctx2", make_prefix_state, op_prefix_repeat, warmup, iters)

        # Annotate projected full-model metrics & effective BW
        for r, bytes_rw in [
            (r_roll, full_roll_bytes_rw + slot_bytes_rw),
            (r_cat, full_roll_bytes_rw),
            (r_slot, slot_bytes_rw),
            (r_idx, slot_bytes_rw),
            (r_rep, total_kv_bytes * (1.0 + 1.0 / B)),
            (r_pref, total_kv_bytes * (ctx_frames / T) * (1.0 + 1.0 / B)),
        ]:
            r["full_model_est_ms"] = r["median_ms"] * scale_factor
            r["full_model_transient_gib"] = (r["transient_alloc_bytes"] * scale_factor) / (1024.0**3)
            r["eff_bw_gb_s"] = bytes_rw / 1e9 / (r["full_model_est_ms"] * 1e-3)

        speedup_roll_vs_slot = r_roll["median_ms"] / max(r_slot["median_ms"], 1e-9)
        speedup_cat_vs_slot = r_cat["median_ms"] / max(r_slot["median_ms"], 1e-9)
        speedup_roll_vs_idx = r_roll["median_ms"] / max(r_idx["median_ms"], 1e-9)

        entry = {
            "config": name,
            "L": L,
            "B": B,
            "Hkv": Hkv,
            "T": T,
            "S": S,
            "D": D,
            "mode": mode,
            "scale_factor_to_full_model": scale_factor,
            "full_model_kv_gib": total_kv_bytes / (1024.0**3),
            "active_kv_gib": active_kv_bytes / (1024.0**3),
            "mem_avail_gib_at_start": avail,
            "speedup_roll_gather_over_slot_slice": speedup_roll_vs_slot,
            "speedup_cat_roll_over_slot_slice": speedup_cat_vs_slot,
            "speedup_roll_gather_over_slot_index": speedup_roll_vs_idx,
            "ops": {
                "full_ring_roll_gather": r_roll,
                "torch_cat_roll": r_cat,
                "single_slot_slice_copy": r_slot,
                "single_slot_index_copy": r_idx,
                "eager_repeat_full_T8": r_rep,
                "eager_repeat_prefix_ctx2": r_pref,
            },
        }
        print(
            f"[KV] {name:26s} KV={entry['full_model_kv_gib']:5.2f} GiB | "
            f"roll={r_roll['full_model_est_ms']:6.1f} ms (+{r_roll['full_model_transient_gib']:.2f} GiB, {r_roll['eff_bw_gb_s']:.0f} GB/s) | "
            f"cat={r_cat['full_model_est_ms']:6.1f} ms | "
            f"slot={r_slot['full_model_est_ms']:5.2f} ms (+{r_slot['full_model_transient_gib']:.3f} GiB) | "
            f"rep={r_rep['full_model_est_ms']:6.1f} ms | "
            f"roll/slot={speedup_roll_vs_slot:5.2f}x",
            flush=True,
        )
        results.append(entry)
    return results


def _euler_xyz_to_mat_gpu(theta: torch.Tensor) -> torch.Tensor:
    """Vectorized GPU extrinsic/intrinsic Euler-XYZ -> 3x3 rotation matrix matching scipy 'xyz'."""
    # scipy Rotation.from_euler("xyz", [x, y, z]) is extrinsic Rz(z) @ Ry(y) @ Rx(x)
    cx, cy, cz = torch.cos(theta).unbind(-1)
    sx, sy, sz = torch.sin(theta).unbind(-1)
    r00 = cy * cz
    r01 = cz * sx * sy - cx * sz
    r02 = cx * cz * sy + sx * sz
    r10 = cy * sz
    r11 = cx * cz + sx * sy * sz
    r12 = cx * sy * sz - cz * sx
    r20 = -sy
    r21 = cy * sx
    r22 = cx * cy
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def _mat_to_euler_xyz_gpu(R: torch.Tensor) -> torch.Tensor:
    """Vectorized GPU 3x3 rotation matrix -> scipy extrinsic 'xyz' Euler angles."""
    sy = torch.clamp(-R[..., 2, 0], -1.0, 1.0)
    y = torch.asin(sy)
    cy = torch.cos(y)
    non_singular = cy.abs() > 1e-6
    x_ns = torch.atan2(R[..., 2, 1], R[..., 2, 2])
    z_ns = torch.atan2(R[..., 1, 0], R[..., 0, 0])
    # Gimbal-lock fallback
    x_gl = torch.atan2(-R[..., 1, 2], R[..., 1, 1])
    z_gl = torch.zeros_like(z_ns)
    x = torch.where(non_singular, x_ns, x_gl)
    z = torch.where(non_singular, z_ns, z_gl)
    return torch.stack([x, y, z], dim=-1)


def compute_new_pose_gpu(pose: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """Zero-sync vectorized GPU equivalent of world_model.py:compute_new_pose (DROID path)."""
    p = pose[:, 0].float()
    a = action[:, 0].float()
    new_xyz = p[:, :3] + a[:, :3]
    R_p = _euler_xyz_to_mat_gpu(p[:, 3:6])
    R_d = _euler_xyz_to_mat_gpu(a[:, 3:6])
    new_angle = _mat_to_euler_xyz_gpu(torch.bmm(R_d, R_p))
    new_grip = torch.clamp(p[:, 6:7] + a[:, 6:7], 0.0, 1.0)
    return torch.cat([new_xyz, new_angle, new_grip], dim=-1).unsqueeze(1)


def bench_compute_new_pose() -> Dict[str, Any]:
    """Compare world_model.py CPU scipy-sync proxy vs vectorized GPU tensor math."""
    try:
        from scipy.spatial.transform import Rotation
    except ImportError:
        return {"skipped": True, "reason": "scipy not installed"}

    def compute_new_pose_cpu_scipy(pose: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        device = pose.device
        pose_np = pose[:, 0].float().cpu().numpy()
        action_np = action[:, 0].float().cpu().numpy()
        B_ = pose_np.shape[0]
        new_xyz = pose_np[:, :3] + action_np[:, :3]
        matrices = [Rotation.from_euler("xyz", t, degrees=False).as_matrix() for t in pose_np[:, 3:6]]
        delta_matrices = [Rotation.from_euler("xyz", t, degrees=False).as_matrix() for t in action_np[:, 3:6]]
        angle_diff = [delta_matrices[i] @ matrices[i] for i in range(B_)]
        new_angle = np.stack([Rotation.from_matrix(m).as_euler("xyz", degrees=False) for m in angle_diff], axis=0)
        new_closedness = np.clip(pose_np[:, 6:7] + action_np[:, 6:7], 0.0, 1.0)
        new_pose = np.concatenate([new_xyz, new_angle, new_closedness], axis=-1)
        return torch.from_numpy(new_pose).to(device).float()[:, None]

    rows: List[Dict[str, Any]] = []
    torch.manual_seed(1234)
    for B in [1, 64, 128, 512]:
        pose = torch.randn(B, 1, 7, device="cuda", dtype=torch.float32) * 0.4
        pose[:, :, 6].clamp_(0.0, 1.0)
        action = torch.randn(B, 1, 7, device="cuda", dtype=torch.float32) * 0.08

        # Exact parity check
        ref = compute_new_pose_cpu_scipy(pose, action)
        got = compute_new_pose_gpu(pose, action)
        max_abs_err = float((ref - got).abs().max().item())

        cpu_iters = 20 if B <= 128 else 10
        cpu_wall = time_wall_synced(lambda: compute_new_pose_cpu_scipy(pose, action), warmup=3, iters=cpu_iters)
        gpu_wall = time_wall_synced(lambda: compute_new_pose_gpu(pose, action), warmup=10, iters=40)
        gpu_ev = time_cuda_events(lambda: compute_new_pose_gpu(pose, action), warmup=10, iters=40)

        # Also simulate RoboJEPA step cost over 2400 calls (1B) / 300 calls (22M B=512: 15*2*10)
        speedup_wall = cpu_wall["median_ms"] / max(gpu_wall["median_ms"], 1e-9)
        row = {
            "B": B,
            "max_abs_err": max_abs_err,
            "cpu_scipy_wall": cpu_wall,
            "gpu_vec_wall": gpu_wall,
            "gpu_vec_cuda_event": gpu_ev,
            "speedup_wall": speedup_wall,
            "cpu_cost_per_300_calls_s": cpu_wall["median_ms"] * 300 / 1000.0,
            "cpu_cost_per_2400_calls_s": cpu_wall["median_ms"] * 2400 / 1000.0,
        }
        print(
            f"[POSE] B={B:3d} | cpu_scipy={cpu_wall['median_ms']:7.3f} ms | "
            f"gpu_wall={gpu_wall['median_ms']:6.3f} ms | gpu_ev={gpu_ev['median_ms']:6.3f} ms | "
            f"speedup={speedup_wall:6.1f}x | max_err={max_abs_err:.2e}",
            flush=True,
        )
        rows.append(row)
    return {"skipped": False, "rows": rows}


def compute_ridge_points(stream_rows: List[Dict[str, Any]], gemm_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    dram_rows = [r for r in stream_rows if not r.get("skipped") and r["size_mib"] >= 256]
    triad_gbs = max(r["triad"]["bw_gb_s"] for r in dram_rows) if dram_rows else 0.0
    copy_gbs = max(r["copy"]["bw_gb_s"] for r in dram_rows) if dram_rows else 0.0
    peaks: Dict[str, Dict[str, Any]] = {}
    for mode in ("fp32_ieee", "tf32", "bf16", "fp16"):
        mrows = [r for r in gemm_rows if not r.get("skipped") and r["mode"] == mode]
        if mrows:
            best = max(mrows, key=lambda r: r["tflops"])
            peaks[mode] = {
                "peak_tflops": best["tflops"],
                "best_shape": best["label"],
                "ridge_vs_triad_flop_per_byte": (best["tflops"] * 1000.0 / triad_gbs) if triad_gbs > 0 else None,
                "ridge_vs_copy_flop_per_byte": (best["tflops"] * 1000.0 / copy_gbs) if copy_gbs > 0 else None,
            }
    return {
        "max_dram_triad_gb_s": triad_gbs,
        "max_dram_copy_gb_s": copy_gbs,
        "modes": peaks,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="gb10_roofline_results.json")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print("=== BranchRT Gate-0 GB10 Roofline Probe ===", flush=True)
    env = bench_env()
    print(f"Host={env['hostname']} Device={env['device_name']} Cap={env['capability']} "
          f"MemAvail={env['mem_available_gib']:.2f}/{env['total_memory_gib']:.2f} GiB "
          f"L2={env['l2_cache_bytes']/1024**2:.1f} MiB", flush=True)

    warmup_info = gpu_clock_warmup()
    print(f"Warmup complete:\n{warmup_info['post_warmup_nvidia_smi']}", flush=True)

    stream = bench_stream_bw()
    gemm = bench_gemm()
    kv = bench_kv_cache()
    pose = bench_compute_new_pose()
    ridge = compute_ridge_points(stream, gemm)

    end_mem_gib = mem_available_gib()
    elapsed_s = time.perf_counter() - t_start
    end_smi = run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem",
            "--format=csv",
        ]
    )

    payload = {
        "schema": "branchrt.gate0.gb10_roofline.v1",
        "elapsed_s": round(elapsed_s, 2),
        "min_free_gib_guard": MIN_FREE_GIB,
        "env": env,
        "warmup": warmup_info,
        "post_run_nvidia_smi": end_smi,
        "post_run_mem_available_gib": round(end_mem_gib, 3),
        "stream_bw": stream,
        "gemm_tflops": gemm,
        "ridge_points": ridge,
        "kv_cache": kv,
        "compute_new_pose": pose,
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== DONE in {elapsed_s:.1f} s | MemAvail={end_mem_gib:.2f} GiB | Wrote {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
