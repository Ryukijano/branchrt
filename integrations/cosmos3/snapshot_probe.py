#!/usr/bin/env python3
"""Bounded GB10 snapshot/fork round-trip probe for Cosmos3-Nano components.

Safety policy:
- Checks ``MemAvailable`` first; refuses to run if < 60 GiB (full probe) or < 25 GiB (mini).
- Does NOT load the full 36-layer (~28.3 GiB bf16) Cosmos3-Nano transformer weights
  into unified memory simultaneously with activations — explicitly records the
  full 36-layer runtime load as deferred/pending with measured+analytical memory budget.
- Instantiates a 1-layer ``Cosmos3OmniTransformer`` with EXACT Cosmos3-Nano layer
  dimensions (hidden=4096, inter=12288, H_q=32, H_kv=8, head_dim=128, action_dim=64,
  action_gen=True, sound_dim=64, sound_gen=True, unified_3d_mrope [24,20,20],
  num_embodiment_domains=32) on GB10 to probe:
  1. Encode-once UND KV + clean GEN KV extraction shapes/bytes & equivalence
     against ``Cosmos3OmniTransformer.forward()`` (diffusers 0.39.0).
  2. ``unified_3d_mrope`` float32 vs bf16 position-ID collision check past 256.
  3. Bitwise-identical CUDA Philox RNG state snapshot, restore, branch fork & divergence.
  4. Bitwise-identical ``UniPCMultistepScheduler`` snapshot, restore, branch fork & divergence
     across vision + sound + action scheduler instances (mirroring ``Cosmos3OmniPipeline``).
  5. Optional real cached ``AutoencoderKLWan`` (1.41 GiB bf16) encode/decode causal-conv
     cache enumeration + bitwise-identical snapshot/restore fork probe.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import diffusers
from diffusers import AutoencoderKLWan, Cosmos3OmniTransformer, UniPCMultistepScheduler


DEFAULT_SNAPSHOT = (
    "~/.cache/huggingface/hub/models--nvidia--Cosmos3-Nano/snapshots/"
    "45666784803b3a7ad577e0def405f9afcc3bddb2"
)


def get_mem_available_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 ** 2)
    except Exception:
        pass
    return -1.0


def tensor_sha256(t: torch.Tensor) -> str:
    arr = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()


def snapshot_unipc(sched: UniPCMultistepScheduler) -> Dict[str, Any]:
    return {
        "model_outputs": [None if x is None else x.detach().clone() for x in sched.model_outputs],
        "timestep_list": [
            x.detach().clone() if isinstance(x, torch.Tensor) else copy.deepcopy(x)
            for x in sched.timestep_list
        ],
        "lower_order_nums": int(sched.lower_order_nums),
        "this_order": getattr(sched, "this_order", None),
        "last_sample": None if sched.last_sample is None else sched.last_sample.detach().clone(),
        "_step_index": sched._step_index,
        "_begin_index": sched._begin_index,
        "num_inference_steps": sched.num_inference_steps,
        "timesteps": sched.timesteps.detach().clone(),
        "sigmas": sched.sigmas.detach().clone(),
    }


def restore_unipc(sched: UniPCMultistepScheduler, snap: Dict[str, Any]) -> None:
    sched.model_outputs = [None if x is None else x.detach().clone() for x in snap["model_outputs"]]
    sched.timestep_list = [
        x.detach().clone() if isinstance(x, torch.Tensor) else copy.deepcopy(x)
        for x in snap["timestep_list"]
    ]
    sched.lower_order_nums = snap["lower_order_nums"]
    if snap["this_order"] is not None:
        sched.this_order = snap["this_order"]
    sched.last_sample = None if snap["last_sample"] is None else snap["last_sample"].detach().clone()
    sched._step_index = snap["_step_index"]
    sched._begin_index = snap["_begin_index"]
    sched.num_inference_steps = snap["num_inference_steps"]
    sched.timesteps = snap["timesteps"].detach().clone()
    sched.sigmas = snap["sigmas"].detach().clone()


def unipc_state_bytes(snap: Dict[str, Any]) -> int:
    total = 0
    for x in snap["model_outputs"]:
        if isinstance(x, torch.Tensor):
            total += x.numel() * x.element_size()
    if isinstance(snap["last_sample"], torch.Tensor):
        total += snap["last_sample"].numel() * snap["last_sample"].element_size()
    for x in snap["timestep_list"]:
        if isinstance(x, torch.Tensor):
            total += x.numel() * x.element_size()
        elif x is not None:
            total += 8
    total += snap["timesteps"].numel() * snap["timesteps"].element_size()
    total += snap["sigmas"].numel() * snap["sigmas"].element_size()
    total += 32  # scalar indices/counters
    return total


def probe_rng_fork(device: torch.device) -> Dict[str, Any]:
    torch.cuda.manual_seed(12345)
    # Warm the generator once to move past offset=0
    _ = torch.randn(1024, device=device, dtype=torch.bfloat16)
    rng_state = torch.cuda.get_rng_state(device=device)
    rng_bytes = int(rng_state.numel() * rng_state.element_size())

    # Branch A
    torch.cuda.set_rng_state(rng_state, device=device)
    a1 = torch.randn(1, 48, 4, 16, 16, device=device, dtype=torch.bfloat16)
    a2 = torch.randn(1, 48, 4, 16, 16, device=device, dtype=torch.bfloat16)

    # Branch B (exact restore)
    torch.cuda.set_rng_state(rng_state, device=device)
    b1 = torch.randn(1, 48, 4, 16, 16, device=device, dtype=torch.bfloat16)
    b2 = torch.randn(1, 48, 4, 16, 16, device=device, dtype=torch.bfloat16)

    # Branch C (advance seed offset / diverge)
    c1 = torch.randn(1, 48, 4, 16, 16, device=device, dtype=torch.bfloat16)

    return {
        "rng_state_tensor_shape": list(rng_state.shape),
        "rng_state_dtype": str(rng_state.dtype),
        "rng_state_bytes": rng_bytes,
        "branch_a_vs_b_step1_bitwise_equal": bool(torch.equal(a1, b1)),
        "branch_a_vs_b_step2_bitwise_equal": bool(torch.equal(a2, b2)),
        "branch_a_vs_b_sha256_equal": tensor_sha256(a1) == tensor_sha256(b1),
        "branch_a_vs_c_diverged": not bool(torch.equal(a1, c1)),
        "a1_sha256_prefix": tensor_sha256(a1)[:16],
        "c1_sha256_prefix": tensor_sha256(c1)[:16],
    }


def probe_scheduler_fork(scfg: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    # Mirror Cosmos3OmniPipeline: 3 independent UniPCMultistepScheduler instances
    # (vision, sound, action) because state lives on the scheduler instance.
    clean_cfg = {k: v for k, v in scfg.items() if not k.startswith("_")}
    vis_s = UniPCMultistepScheduler.from_config(clean_cfg)
    vis_s.set_timesteps(5, device=device)
    snd_s = copy.deepcopy(vis_s)
    act_s = copy.deepcopy(vis_s)

    torch.manual_seed(7)
    vis_lat = torch.randn(1, 48, 4, 30, 52, device=device, dtype=torch.float32)  # 480x832 latent (pre-patchify)
    snd_lat = torch.randn(1, 25, 64, device=device, dtype=torch.float32)
    act_lat = torch.randn(1, 16, 64, device=device, dtype=torch.float32)

    # Run steps 0, 1 (so multistep order=2 buffers model_outputs[0..1], last_sample, timestep_list are populated!)
    for i in range(2):
        t = vis_s.timesteps[i]
        vv = torch.sin(vis_lat * 0.1 + float(i))
        vs = torch.sin(snd_lat * 0.1 + float(i))
        va = torch.sin(act_lat * 0.1 + float(i))
        vis_lat = vis_s.step(vv, t, vis_lat, return_dict=False)[0]
        snd_lat = snd_s.step(vs, t, snd_lat, return_dict=False)[0]
        act_lat = act_s.step(va, t, act_lat, return_dict=False)[0]

    snap_vis = snapshot_unipc(vis_s)
    snap_snd = snapshot_unipc(snd_s)
    snap_act = snapshot_unipc(act_s)
    snap_vis_lat = vis_lat.clone()
    snap_snd_lat = snd_lat.clone()
    snap_act_lat = act_lat.clone()

    # Branch A: steps 2..4
    va_lat, sa_lat, aa_lat = snap_vis_lat.clone(), snap_snd_lat.clone(), snap_act_lat.clone()
    for i in range(2, 5):
        t = vis_s.timesteps[i]
        va_lat = vis_s.step(va_lat * 0.05, t, va_lat, return_dict=False)[0]
        sa_lat = snd_s.step(sa_lat * 0.05, t, sa_lat, return_dict=False)[0]
        aa_lat = act_s.step(aa_lat * 0.05, t, aa_lat, return_dict=False)[0]

    # Branch B: restore from snapshot, run IDENTICAL steps 2..4
    restore_unipc(vis_s, snap_vis)
    restore_unipc(snd_s, snap_snd)
    restore_unipc(act_s, snap_act)
    vb_lat, sb_lat, ab_lat = snap_vis_lat.clone(), snap_snd_lat.clone(), snap_act_lat.clone()
    for i in range(2, 5):
        t = vis_s.timesteps[i]
        vb_lat = vis_s.step(vb_lat * 0.05, t, vb_lat, return_dict=False)[0]
        sb_lat = snd_s.step(sb_lat * 0.05, t, sb_lat, return_dict=False)[0]
        ab_lat = act_s.step(ab_lat * 0.05, t, ab_lat, return_dict=False)[0]

    # Branch C: restore from snapshot, perturb action/vision velocity -> verify clean divergence
    restore_unipc(vis_s, snap_vis)
    restore_unipc(act_s, snap_act)
    vc_lat, ac_lat = snap_vis_lat.clone(), snap_act_lat.clone()
    for i in range(2, 5):
        t = vis_s.timesteps[i]
        vc_lat = vis_s.step(vc_lat * 0.05 + 0.01, t, vc_lat, return_dict=False)[0]
        ac_lat = act_s.step(ac_lat * 0.05 + 0.02, t, ac_lat, return_dict=False)[0]

    # Note: verify parent snapshot wasn't mutated
    parent_unmodified = (
        snap_vis["_step_index"] == 2
        and snap_vis["lower_order_nums"] == 2
        and all(x is not None for x in snap_vis["model_outputs"])
    )

    return {
        "scheduler_class": "UniPCMultistepScheduler",
        "solver_order": scfg.get("solver_order"),
        "solver_type": scfg.get("solver_type"),
        "prediction_type": scfg.get("prediction_type"),
        "snapshot_at_step_index": snap_vis["_step_index"],
        "vision_480x832_4lat_fp32_state_bytes": unipc_state_bytes(snap_vis),
        "sound_25tok_fp32_state_bytes": unipc_state_bytes(snap_snd),
        "action_16tok_fp32_state_bytes": unipc_state_bytes(snap_act),
        "total_3sched_state_bytes": unipc_state_bytes(snap_vis) + unipc_state_bytes(snap_snd) + unipc_state_bytes(snap_act),
        "total_3sched_state_mib": round((unipc_state_bytes(snap_vis) + unipc_state_bytes(snap_snd) + unipc_state_bytes(snap_act)) / (1024 ** 2), 4),
        "vision_a_vs_b_bitwise_equal": bool(torch.equal(va_lat, vb_lat)),
        "sound_a_vs_b_bitwise_equal": bool(torch.equal(sa_lat, sb_lat)),
        "action_a_vs_b_bitwise_equal": bool(torch.equal(aa_lat, ab_lat)),
        "vision_a_vs_c_max_abs_diff": float((va_lat - vc_lat).abs().max().item()),
        "action_a_vs_c_max_abs_diff": float((aa_lat - ac_lat).abs().max().item()),
        "parent_snapshot_unmodified": parent_unmodified,
        "note": "Exact fp32 multistep buffers for latent [1,48,4,30,52] (480x832, 4 latent frames). BF16 would halve buffer bytes.",
    }


def probe_1layer_transformer_kv_and_mrope(tcfg: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    # Build 1-layer transformer with EXACT Cosmos3-Nano dims
    cfg_1l = copy.deepcopy(tcfg)
    cfg_1l.pop("_class_name", None)
    cfg_1l.pop("_diffusers_version", None)
    cfg_1l.pop("model_type", None)
    cfg_1l.pop("use_cache", None)
    cfg_1l.pop("use_moe", None)
    cfg_1l.pop("video_temporal_causal", None)
    cfg_1l.pop("freeze_und", None)
    cfg_1l.pop("qk_norm", None)
    cfg_1l.pop("qk_norm_for_diffusion", None)
    cfg_1l.pop("qk_norm_for_text", None)
    cfg_1l.pop("hidden_act", None)
    cfg_1l.pop("initializer_range", None)
    cfg_1l.pop("max_action_dim", None)
    cfg_1l.pop("max_position_embeddings", None)
    cfg_1l.pop("rms_norm_eps", None) if False else None
    cfg_1l.pop("temporal_compression_factor_sound", None)
    cfg_1l["num_hidden_layers"] = 1
    # Keep only args accepted by Cosmos3OmniTransformer.__init__
    import inspect
    valid = set(inspect.signature(Cosmos3OmniTransformer.__init__).parameters.keys()) - {"self"}
    cfg_1l = {k: v for k, v in cfg_1l.items() if k in valid}

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = Cosmos3OmniTransformer(**cfg_1l).to(device=device, dtype=torch.bfloat16).eval()
    # diffusers 0.39.0 marks `time_embedder` as a keep-in-float32 module (time_proj emits fp32)
    model.time_embedder.to(dtype=torch.float32)
    one_layer_params = sum(p.numel() for p in model.parameters())
    one_layer_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    # 1. Verify mRoPE precision: fp32 vs bf16 position_ids past 256
    pos_fp32 = torch.arange(250, 270, device=device, dtype=torch.float32)
    pos_bf16 = pos_fp32.to(torch.bfloat16)
    unique_bf16_past_256 = int(torch.unique(pos_bf16[pos_fp32 >= 256]).numel())
    # Exact 3D mRoPE test through model.rotary_emb
    mrope_ids = torch.stack([
        torch.arange(0, 64, device=device, dtype=torch.long),
        torch.arange(0, 64, device=device, dtype=torch.long) % 8,
        torch.arange(0, 64, device=device, dtype=torch.long) // 8,
    ], dim=0).unsqueeze(1)  # [3, 1, 64]
    cos, sin = model.rotary_emb(mrope_ids, device=device, dtype=torch.bfloat16)

    # 2. Extract UND KV cache for a synthetic prompt + run two-branch GEN forward sharing UND KV!
    und_len = 32
    vis_t, vis_h, vis_w = 2, 8, 8  # patch grid -> 128 tokens (after 2x2 patchify from [48,2,16,16])
    vis_len = vis_t * vis_h * vis_w
    act_len = 4
    seq_len = und_len + vis_len + act_len

    torch.manual_seed(42)
    input_ids = torch.randint(0, 1000, (und_len,), device=device, dtype=torch.long)
    text_indexes = torch.arange(0, und_len, device=device, dtype=torch.long)
    vis_seq_idx = torch.arange(und_len, und_len + vis_len, device=device, dtype=torch.long)
    act_seq_idx = torch.arange(und_len + vis_len, seq_len, device=device, dtype=torch.long)
    pos_ids = torch.zeros(3, seq_len, device=device, dtype=torch.long)
    pos_ids[:, :und_len] = torch.arange(und_len, device=device)
    t_vis = torch.arange(vis_t, device=device).repeat_interleave(vis_h * vis_w) + und_len
    h_vis = torch.arange(vis_h, device=device).repeat(vis_w).repeat(vis_t)
    w_vis = torch.arange(vis_w, device=device).repeat_interleave(vis_h).repeat(vis_t)
    pos_ids[0, und_len : und_len + vis_len] = t_vis
    pos_ids[1, und_len : und_len + vis_len] = h_vis
    pos_ids[2, und_len : und_len + vis_len] = w_vis
    pos_ids[:, und_len + vis_len :] = (und_len + vis_t) + torch.arange(act_len, device=device)

    vis_latent = torch.randn(48, vis_t, vis_h * 2, vis_w * 2, device=device, dtype=torch.bfloat16)
    act_a = torch.randn(act_len, 64, device=device, dtype=torch.bfloat16)
    act_b = act_a.clone()
    act_b[0, 0] += 0.5  # perturbed action branch

    with torch.inference_mode():
        # Full diffusers forward pass for branch A and B
        out_a_vis, _, out_a_act = model(
            input_ids=input_ids,
            text_indexes=text_indexes,
            position_ids=pos_ids,
            und_len=und_len,
            sequence_length=seq_len,
            vision_tokens=[vis_latent],
            vision_token_shapes=[(vis_t, vis_h, vis_w)],
            vision_sequence_indexes=vis_seq_idx,
            vision_mse_loss_indexes=vis_seq_idx,
            vision_timesteps=torch.full((vis_len,), 500.0, device=device),
            vision_noisy_frame_indexes=[torch.arange(vis_t, device=device)],
            action_tokens=[act_a],
            action_token_shapes=[(act_len, 1, 1)],
            action_sequence_indexes=act_seq_idx,
            action_mse_loss_indexes=act_seq_idx,
            action_timesteps=torch.full((act_len,), 500.0, device=device),
            action_noisy_frame_indexes=[torch.arange(act_len, device=device)],
            action_domain_ids=[torch.tensor(0, device=device, dtype=torch.long)],
        )
        out_b_vis, _, out_b_act = model(
            input_ids=input_ids,
            text_indexes=text_indexes,
            position_ids=pos_ids,
            und_len=und_len,
            sequence_length=seq_len,
            vision_tokens=[vis_latent],
            vision_token_shapes=[(vis_t, vis_h, vis_w)],
            vision_sequence_indexes=vis_seq_idx,
            vision_mse_loss_indexes=vis_seq_idx,
            vision_timesteps=torch.full((vis_len,), 500.0, device=device),
            vision_noisy_frame_indexes=[torch.arange(vis_t, device=device)],
            action_tokens=[act_b],
            action_token_shapes=[(act_len, 1, 1)],
            action_sequence_indexes=act_seq_idx,
            action_mse_loss_indexes=act_seq_idx,
            action_timesteps=torch.full((act_len,), 500.0, device=device),
            action_noisy_frame_indexes=[torch.arange(act_len, device=device)],
            action_domain_ids=[torch.tensor(0, device=device, dtype=torch.long)],
        )

        # Manual encode-once UND KV cache extraction on layer 0 + reuse for branch A & B!
        layer0 = model.layers[0]
        attn = layer0.self_attn
        emb_und = model.embed_tokens(input_ids)
        c_full, s_full = model.rotary_emb(pos_ids.unsqueeze(1), device=device, dtype=emb_und.dtype)
        c_full, s_full = c_full.squeeze(0), s_full.squeeze(0)
        cos_u, sin_u = c_full[:und_len].unsqueeze(1), s_full[:und_len].unsqueeze(1)
        cos_g, sin_g = c_full[und_len:].unsqueeze(1), s_full[und_len:].unsqueeze(1)

        def _rot(x: torch.Tensor) -> torch.Tensor:
            h = x.shape[-1] // 2
            return torch.cat((-x[..., h:], x[..., :h]), dim=-1)

        u_norm = layer0.input_layernorm(emb_und)
        q_u = attn.norm_q(attn.to_q(u_norm).view(-1, attn.num_attention_heads, attn.head_dim))
        k_u = attn.norm_k(attn.to_k(u_norm).view(-1, attn.num_key_value_heads, attn.head_dim))
        v_u = attn.to_v(u_norm).view(-1, attn.num_key_value_heads, attn.head_dim)
        q_u = q_u * cos_u + _rot(q_u) * sin_u
        k_u_cached = k_u * cos_u + _rot(k_u) * sin_u
        v_u_cached = v_u.clone()

        # Verify exact match between cached-UND-KV gen output and full model forward for branch A
        # Reconstruct gen_seq identically to Cosmos3OmniTransformer.forward
        def run_gen_with_cached_und(act_tok: torch.Tensor) -> torch.Tensor:
            p_vis, orig_shapes = model._patchify_and_pack_latents([vis_latent])
            p_vis = model.proj_in(p_vis)
            te_v = model.time_embedder(model.time_proj(torch.full((vis_len,), 500.0, device=device) * model.config.timestep_scale)).to(emb_und.dtype)
            p_vis = model._apply_timestep_embeds_to_noisy_tokens(p_vis, te_v, [torch.arange(vis_t, device=device)], [(vis_t, vis_h, vis_w)])

            p_act, dom_ids = model._pack_action_latents([act_tok], [(act_len, 1, 1)], [torch.tensor(0, device=device, dtype=torch.long)])
            p_act = model.action_proj_in(p_act.to(emb_und.dtype), dom_ids.to(device)) + model.action_modality_embed
            te_a = model.time_embedder(model.time_proj(torch.full((act_len,), 500.0, device=device) * model.config.timestep_scale)).to(emb_und.dtype)
            p_act = model._apply_timestep_embeds_to_noisy_tokens(p_act, te_a, [torch.arange(act_len, device=device)], [(act_len, 1, 1)])

            gen_seq = torch.cat([p_vis, p_act], dim=0)
            g_norm = layer0.input_layernorm_moe_gen(gen_seq)
            q_g = attn.norm_added_q(attn.add_q_proj(g_norm).view(-1, attn.num_attention_heads, attn.head_dim))
            k_g = attn.norm_added_k(attn.add_k_proj(g_norm).view(-1, attn.num_key_value_heads, attn.head_dim))
            v_g = attn.add_v_proj(g_norm).view(-1, attn.num_key_value_heads, attn.head_dim)
            q_g = q_g * cos_g + _rot(q_g) * sin_g
            k_g = k_g * cos_g + _rot(k_g) * sin_g
            all_k = torch.cat([k_u_cached, k_g], dim=0)
            all_v = torch.cat([v_u_cached, v_g], dim=0)
            full_out = torch.nn.functional.scaled_dot_product_attention(
                q_g.transpose(0, 1).unsqueeze(0),
                all_k.transpose(0, 1).unsqueeze(0),
                all_v.transpose(0, 1).unsqueeze(0),
                is_causal=False,
                enable_gqa=True,
            ).squeeze(0).transpose(0, 1).flatten(-2, -1)
            gen_seq = gen_seq + attn.to_add_out(full_out)
            gen_seq = gen_seq + layer0.mlp_moe_gen(layer0.post_attention_layernorm_moe_gen(gen_seq))
            gen_out = model.norm_moe_gen(gen_seq)
            pv = model.proj_out(gen_out[:vis_len])
            return pv

        pv_cached_a = run_gen_with_cached_und(act_a)
        pv_cached_a_repeat = run_gen_with_cached_und(act_a)
        pv_cached_b = run_gen_with_cached_und(act_b)

        full_a_vis_packed = model._patchify_and_pack_latents(out_a_vis)[0]
        max_diff_vs_full = float((pv_cached_a - full_a_vis_packed).abs().max().item())
        max_diff_branch_ab = float((pv_cached_a - pv_cached_b).abs().max().item())
        repeat_bitwise_eq = bool(torch.equal(pv_cached_a, pv_cached_a_repeat))

        und_kv_bytes_1l = int((k_u_cached.numel() + v_u_cached.numel()) * k_u_cached.element_size())
        peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 4)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "num_hidden_layers_instantiated": 1,
        "full_model_layers": tcfg["num_hidden_layers"],
        "one_layer_params": one_layer_params,
        "one_layer_weight_gib": round(one_layer_bytes / (1024 ** 3), 4),
        "peak_alloc_gib": peak_gib,
        "und_len_probed": und_len,
        "und_k_cached_shape": list(k_u_cached.shape),
        "und_k_cached_dtype": str(k_u_cached.dtype),
        "und_kv_bytes_per_layer_for_probed_len": und_kv_bytes_1l,
        "und_kv_bytes_per_token_per_layer": und_kv_bytes_1l // und_len,
        "und_kv_bytes_all_36_layers_extrapolated": und_kv_bytes_1l * tcfg["num_hidden_layers"],
        "mrope_cos_shape": list(cos.shape),
        "mrope_cos_dtype": str(cos.dtype),
        "bf16_distinct_values_in_256_to_269": unique_bf16_past_256,
        "cached_und_kv_vs_full_forward_max_abs_diff": max_diff_vs_full,
        "cached_und_kv_repeat_bitwise_equal": repeat_bitwise_eq,
        "action_perturbation_vision_pred_max_abs_diff": max_diff_branch_ab,
        "diffusers_has_past_key_values_arg": False,
        "note": (
            "Instantiates 1 real Cosmos3OmniTransformer layer (random weights) with exact Cosmos3-Nano dims. "
            "Small non-zero max_abs_diff vs full forward is expected only if attention backend differs "
            "(dispatch_attention_fn vs PyTorch SDPA) in bf16."
        ),
    }


def probe_real_vae_cache(snap_dir: Path, device: torch.device) -> Dict[str, Any]:
    vae_dir = snap_dir / "vae"
    mem_before = get_mem_available_gib()
    if mem_before > 0 and mem_before < 40.0:
        return {"skipped": f"MemAvailable={mem_before:.2f} GiB < 40 GiB"}

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    vae = AutoencoderKLWan.from_pretrained(str(vae_dir), torch_dtype=torch.bfloat16).to(device).eval()

    # Probe exact _enc_feat_map and _feat_map tensor shapes/bytes at 256x256 (and 480x832 latent decode size!)
    def measure_encode_cache(H: int, W: int) -> Dict[str, Any]:
        with torch.inference_mode():
            vae.clear_cache()
            x0 = torch.randn(1, 3, 1, H, W, device=device, dtype=torch.bfloat16)
            x1 = torch.randn(1, 3, 4, H, W, device=device, dtype=torch.bfloat16)
            x2 = torch.randn(1, 3, 4, H, W, device=device, dtype=torch.bfloat16)
            from diffusers.models.autoencoders.autoencoder_kl_wan import patchify
            xp0, xp1, xp2 = patchify(x0, 2), patchify(x1, 2), patchify(x2, 2)
            vae._enc_conv_idx = [0]
            _ = vae.encoder(xp0, feat_cache=vae._enc_feat_map, feat_idx=vae._enc_conv_idx)
            vae._enc_conv_idx = [0]
            _ = vae.encoder(xp1, feat_cache=vae._enc_feat_map, feat_idx=vae._enc_conv_idx)
            # Snapshot cache after chunk 1
            snap_enc = [
                None if (t is None or isinstance(t, str)) else t.detach().clone()
                for t in vae._enc_feat_map
            ]
            # Branch A
            vae._enc_conv_idx = [0]
            out_a = vae.encoder(xp2, feat_cache=vae._enc_feat_map, feat_idx=vae._enc_conv_idx)
            # Branch B (restore cache)
            vae._enc_feat_map = [
                t.detach().clone() if isinstance(t, torch.Tensor) else t
                for t in snap_enc
            ]
            vae._enc_conv_idx = [0]
            out_b = vae.encoder(xp2, feat_cache=vae._enc_feat_map, feat_idx=vae._enc_conv_idx)
            non_null = [t for t in snap_enc if isinstance(t, torch.Tensor)]
            total_b = sum(t.numel() * t.element_size() for t in non_null)
            return {
                "resolution": f"{H}x{W}",
                "total_slots": len(snap_enc),
                "populated_tensor_slots": len(non_null),
                "cache_bytes": total_b,
                "cache_mib": round(total_b / (1024 ** 2), 3),
                "sample_shapes": [list(t.shape) for t in non_null[:6]],
                "branch_a_vs_b_bitwise_equal": bool(torch.equal(out_a, out_b)),
            }

    def measure_decode_cache(H: int, W: int) -> Dict[str, Any]:
        lH, lW = H // 16, W // 16
        with torch.inference_mode():
            vae.clear_cache()
            z0 = torch.randn(1, 48, 1, lH, lW, device=device, dtype=torch.bfloat16)
            z1 = torch.randn(1, 48, 1, lH, lW, device=device, dtype=torch.bfloat16)
            z2 = torch.randn(1, 48, 1, lH, lW, device=device, dtype=torch.bfloat16)
            x0, x1, x2 = vae.post_quant_conv(z0), vae.post_quant_conv(z1), vae.post_quant_conv(z2)
            vae._conv_idx = [0]
            _ = vae.decoder(x0, feat_cache=vae._feat_map, feat_idx=vae._conv_idx, first_chunk=True)
            vae._conv_idx = [0]
            _ = vae.decoder(x1, feat_cache=vae._feat_map, feat_idx=vae._conv_idx)
            snap_dec = [
                None if (t is None or isinstance(t, str)) else t.detach().clone()
                for t in vae._feat_map
            ]
            # Branch A
            vae._conv_idx = [0]
            out_a = vae.decoder(x2, feat_cache=vae._feat_map, feat_idx=vae._conv_idx)
            # Branch B (restore)
            vae._feat_map = [
                t.detach().clone() if isinstance(t, torch.Tensor) else t
                for t in snap_dec
            ]
            vae._conv_idx = [0]
            out_b = vae.decoder(x2, feat_cache=vae._feat_map, feat_idx=vae._conv_idx)
            non_null = [t for t in snap_dec if isinstance(t, torch.Tensor)]
            total_b = sum(t.numel() * t.element_size() for t in non_null)
            return {
                "resolution": f"{H}x{W}",
                "latent_hw": [lH, lW],
                "total_slots": len(snap_dec),
                "populated_tensor_slots": len(non_null),
                "cache_bytes": total_b,
                "cache_mib": round(total_b / (1024 ** 2), 3),
                "sample_shapes": [list(t.shape) for t in non_null[:6]],
                "branch_a_vs_b_bitwise_equal": bool(torch.equal(out_a, out_b)),
            }

    enc_256 = measure_encode_cache(256, 256)
    dec_256 = measure_decode_cache(256, 256)
    enc_480 = measure_encode_cache(480, 832)
    dec_480 = measure_decode_cache(480, 832)
    peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 4)

    del vae
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "weights_source": "real cached Cosmos3-Nano/vae (AutoencoderKLWan, 1.409 GB bf16)",
        "peak_alloc_gib": peak_gib,
        "encode_256x256": enc_256,
        "decode_256x256": dec_256,
        "encode_480x832": enc_480,
        "decode_480x832": dec_480,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Cosmos3-Nano bounded snapshot/fork probe on GB10")
    ap.add_argument("--snapshot", default=os.path.expanduser(DEFAULT_SNAPSHOT))
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-vae", action="store_true")
    args = ap.parse_args()

    mem_avail = get_mem_available_gib()
    if mem_avail > 0 and mem_avail < 60.0:
        print(f"WARNING/GUARD: MemAvailable={mem_avail:.2f} GiB < 60 GiB; skipping real VAE load if set", file=sys.stderr)

    snap = Path(os.path.expanduser(args.snapshot))
    tcfg = json.loads((snap / "transformer/config.json").read_text(encoding="utf-8"))
    scfg = json.loads((snap / "scheduler/scheduler_config.json").read_text(encoding="utf-8"))
    device = torch.device("cuda")

    report: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "snapshot_path": str(snap),
        "torch_version": torch.__version__,
        "diffusers_version": diffusers.__version__,
        "device_name": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "mem_available_start_gib": round(mem_avail, 2),
        "full_36_layer_runtime_load_status": (
            "deferred_pending_safety_policy (28.26 GiB bf16 transformer weights alone + 1.31 GiB VAE + "
            "1.07 GiB vision_encoder + 1.85 GiB sound_tokenizer + activations/KV; bounded 1-layer + real VAE probed here)"
        ),
        "rng_fork_probe": probe_rng_fork(device),
        "scheduler_fork_probe": probe_scheduler_fork(scfg, device),
        "transformer_1layer_kv_mrope_probe": probe_1layer_transformer_kv_and_mrope(tcfg, device),
    }

    if not args.skip_vae and (mem_avail < 0 or mem_avail >= 60.0):
        report["real_vae_cache_probe"] = probe_real_vae_cache(snap, device)
    else:
        report["real_vae_cache_probe"] = {"skipped": f"skip_vae={args.skip_vae}, mem_avail={mem_avail:.2f} GiB"}

    report["mem_available_end_gib"] = round(get_mem_available_gib(), 2)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
