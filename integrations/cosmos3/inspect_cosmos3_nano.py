#!/usr/bin/env python3
"""Read-only header & config inspection for cached NVIDIA Cosmos3-Nano (and sibling Cosmos caches).

Uses ``safetensors.safe_open`` metadata reads ONLY so we never map or load the
full ~29 GiB transformer shards into unified memory on DGX Spark GB10.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from safetensors import safe_open


DEFAULT_COSMOS3 = (
    "~/.cache/huggingface/hub/models--nvidia--Cosmos3-Nano/snapshots/"
    "45666784803b3a7ad577e0def405f9afcc3bddb2"
)


DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
    "F32": 4, "I32": 4, "U32": 4,
    "F64": 8, "I64": 8, "U64": 8,
}


def inspect_safetensors_dir(comp_dir: Path, sample_layer_prefix: str | None = None) -> Dict[str, Any]:
    files = sorted(comp_dir.glob("*.safetensors"))
    if not files:
        return {"present": False, "dir": str(comp_dir), "shards": 0}

    total_params = 0
    total_bytes = 0
    total_file_bytes = 0
    dtype_counts: Counter[str] = Counter()
    dtype_bytes: Counter[str] = Counter()
    key_count = 0
    sample_tensors: List[Dict[str, Any]] = []
    non_layer_tensors: List[Dict[str, Any]] = []
    group_stats: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"count": 0, "params": 0, "bytes": 0})
    shard_summaries: List[Dict[str, Any]] = []

    for fp in files:
        real_fp = fp.resolve()
        fbytes = real_fp.stat().st_size
        total_file_bytes += fbytes
        s_params = 0
        s_bytes = 0
        s_keys = 0
        with safe_open(str(fp), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            s_keys = len(keys)
            key_count += s_keys
            for k in keys:
                sl = f.get_slice(k)
                shape = list(sl.get_shape())
                dtype = str(sl.get_dtype())
                numel = 1
                for d in shape:
                    numel *= d
                b = numel * DTYPE_BYTES.get(dtype, 0)
                total_params += numel
                total_bytes += b
                s_params += numel
                s_bytes += b
                dtype_counts[dtype] += 1
                dtype_bytes[dtype] += b

                parts = k.split(".")
                if parts[0] == "layers" and len(parts) >= 4:
                    grp = "layers.*." + ".".join(parts[2:4])
                elif len(parts) >= 2:
                    grp = ".".join(parts[:2])
                else:
                    grp = parts[0]
                gs = group_stats[grp]
                gs["count"] += 1
                gs["params"] += numel
                gs["bytes"] += b

                rec = {"key": k, "shape": shape, "dtype": dtype, "numel": numel, "bytes": b, "shard": fp.name}
                if sample_layer_prefix and k.startswith(sample_layer_prefix):
                    sample_tensors.append(rec)
                if not k.startswith("layers.") and len(non_layer_tensors) < 80:
                    non_layer_tensors.append(rec)
        shard_summaries.append({
            "name": fp.name,
            "file_bytes": fbytes,
            "file_gib": round(fbytes / (1024 ** 3), 4),
            "num_tensors": s_keys,
            "tensor_bytes": s_bytes,
            "params": s_params,
        })

    return {
        "present": True,
        "dir": str(comp_dir),
        "shards": len(files),
        "num_tensors": key_count,
        "total_params": total_params,
        "total_params_billions": round(total_params / 1e9, 4),
        "total_tensor_bytes": total_bytes,
        "total_tensor_gib": round(total_bytes / (1024 ** 3), 4),
        "total_file_bytes": total_file_bytes,
        "total_file_gib": round(total_file_bytes / (1024 ** 3), 4),
        "dtype_counts": dict(dtype_counts),
        "dtype_bytes": dict(dtype_bytes),
        "shard_summaries": shard_summaries,
        "group_stats": dict(sorted(group_stats.items())),
        "sample_layer_tensors": sample_tensors,
        "non_layer_tensors": non_layer_tensors,
    }


def read_json_if_exists(p: Path) -> Any:
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def compute_exact_kv_budget(tcfg: Dict[str, Any]) -> Dict[str, Any]:
    L = tcfg["num_hidden_layers"]
    H_q = tcfg["num_attention_heads"]
    H_kv = tcfg["num_key_value_heads"]
    D = tcfg["head_dim"]
    dtype_bytes = 2 if tcfg.get("dtype", "bfloat16") in ("bfloat16", "float16") else 4
    # Per token, per layer: K + V = 2 * H_kv * D * dtype_bytes
    per_tok_per_layer = 2 * H_kv * D * dtype_bytes
    per_tok_all_layers = L * per_tok_per_layer
    # Patchified latent spatial tokens per latent frame (patch_size=2 in transformer)
    p = tcfg["latent_patch_size"]
    # VAE spatial compression = 16, temporal = 4 (verified separately in vae_cfg)
    return {
        "num_hidden_layers": L,
        "num_attention_heads": H_q,
        "num_key_value_heads": H_kv,
        "head_dim": D,
        "gqa_ratio": H_q // H_kv,
        "dtype": tcfg.get("dtype"),
        "bytes_per_element": dtype_bytes,
        "kv_bytes_per_token_per_layer": per_tok_per_layer,
        "kv_bytes_per_token_all_layers": per_tok_all_layers,
        "kv_kib_per_token_all_layers": round(per_tok_all_layers / 1024, 3),
        "kv_bytes_per_1k_tokens_all_layers": per_tok_all_layers * 1024,
        "kv_mib_per_1k_tokens_all_layers": round((per_tok_all_layers * 1024) / (1024 ** 2), 3),
        "kv_mib_by_resolution_and_latent_frames": {
            "256x256_grid_8x8_64tok_per_lat_frame": {
                "tokens_per_latent_frame": (256 // (16 * p)) * (256 // (16 * p)),
                "1_lat_frame_mib": round(64 * per_tok_all_layers / (1024 ** 2), 3),
                "4_lat_frames_13px_mib": round(4 * 64 * per_tok_all_layers / (1024 ** 2), 3),
                "9_lat_frames_33px_mib": round(9 * 64 * per_tok_all_layers / (1024 ** 2), 3),
            },
            "480x832_grid_15x26_390tok_per_lat_frame": {
                "tokens_per_latent_frame": (480 // (16 * p)) * (832 // (16 * p)),
                "1_lat_frame_mib": round(390 * per_tok_all_layers / (1024 ** 2), 3),
                "4_lat_frames_13px_mib": round(4 * 390 * per_tok_all_layers / (1024 ** 2), 3),
                "9_lat_frames_33px_mib": round(9 * 390 * per_tok_all_layers / (1024 ** 2), 3),
                "24_lat_frames_93px_mib": round(24 * 390 * per_tok_all_layers / (1024 ** 2), 3),
            },
            "704x1280_grid_22x40_880tok_per_lat_frame": {
                "tokens_per_latent_frame": (704 // (16 * p)) * (1280 // (16 * p)),
                "1_lat_frame_mib": round(880 * per_tok_all_layers / (1024 ** 2), 3),
                "4_lat_frames_13px_mib": round(4 * 880 * per_tok_all_layers / (1024 ** 2), 3),
                "9_lat_frames_33px_mib": round(9 * 880 * per_tok_all_layers / (1024 ** 2), 3),
                "24_lat_frames_93px_mib": round(24 * 880 * per_tok_all_layers / (1024 ** 2), 3),
            },
        },
        "note": (
            "Applies identically to UND KV cache (to_k/to_v, causal, encode-once per prompt) and "
            "hypothetical committed-clean GEN KV cache (add_k_proj/add_v_proj). "
            "Note: Cosmos3-Nano base config has video_temporal_causal=false and diffusers 0.39.0 "
            "Cosmos3OmniTransformer.forward() does NOT accept past_key_values."
        ),
    }


def inspect_sibling_cosmos_caches() -> Dict[str, Any]:
    hub = Path(os.path.expanduser("~/.cache/huggingface/hub"))
    out: Dict[str, Any] = {}
    targets = [
        "models--nvidia--Cosmos3-Edge-Policy-DROID",
        "models--nvidia--Cosmos-Predict2.5-2B",
        "models--nvidia--Cosmos-Policy-ALOHA-Predict2-2B",
        "models--nvidia--Cosmos-Policy-LIBERO-Predict2-2B",
        "models--Wan-AI--Wan2.2-TI2V-5B",
    ]
    for name in targets:
        d = hub / name / "snapshots"
        if not d.exists():
            out[name] = {"present": False}
            continue
        snaps = sorted(p.name for p in d.iterdir() if p.is_dir())
        entry: Dict[str, Any] = {"present": True, "snapshots": snaps}
        if snaps:
            sp = d / snaps[0]
            files = []
            for root, _, fnames in os.walk(sp):
                for fn in sorted(fnames):
                    fp = Path(root) / fn
                    rel = str(fp.relative_to(sp))
                    try:
                        sz = fp.resolve().stat().st_size
                    except Exception:
                        sz = -1
                    files.append({"path": rel, "bytes": sz})
            entry["file_count"] = len(files)
            entry["total_bytes"] = sum(f["bytes"] for f in files if f["bytes"] > 0)
            entry["total_gib"] = round(entry["total_bytes"] / (1024 ** 3), 4)
            entry["key_files"] = [f for f in files if f["bytes"] > 10 * 1024 * 1024 or f["path"].endswith("config.json") or f["path"].endswith("model_index.json")][:25]
            tcfg = read_json_if_exists(sp / "transformer/config.json")
            if tcfg:
                entry["transformer_config_summary"] = {
                    k: tcfg.get(k) for k in [
                        "_class_name", "num_hidden_layers", "hidden_size", "num_attention_heads",
                        "num_key_value_heads", "head_dim", "action_dim", "action_gen",
                        "joint_attn_implementation", "video_temporal_causal", "use_cache",
                        "use_moe", "enable_fps_modulation", "num_embodiment_domains",
                    ] if k in tcfg
                }
        out[name] = entry
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect Cosmos3-Nano safetensors headers and configs (read-only)")
    ap.add_argument("--snapshot", default=os.path.expanduser(DEFAULT_COSMOS3))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    snap = Path(os.path.expanduser(args.snapshot))
    if not snap.exists():
        print(f"ERROR: snapshot not found: {snap}", file=sys.stderr)
        return 1

    model_index = read_json_if_exists(snap / "model_index.json")
    tcfg = read_json_if_exists(snap / "transformer/config.json")
    vcfg = read_json_if_exists(snap / "vae/config.json")
    scfg = read_json_if_exists(snap / "scheduler/scheduler_config.json")
    vecfg = read_json_if_exists(snap / "vision_encoder/config.json")
    acfg = read_json_if_exists(snap / "sound_tokenizer/config.json")

    transformer_st = inspect_safetensors_dir(snap / "transformer", sample_layer_prefix="layers.0.")
    vae_st = inspect_safetensors_dir(snap / "vae", sample_layer_prefix=None)
    ve_st = inspect_safetensors_dir(snap / "vision_encoder", sample_layer_prefix="blocks.0.")
    sound_st = inspect_safetensors_dir(snap / "sound_tokenizer", sample_layer_prefix=None)

    report = {
        "snapshot_path": str(snap),
        "configs": {
            "model_index": model_index,
            "transformer": tcfg,
            "vae": vcfg,
            "scheduler": scfg,
            "vision_encoder": vecfg,
            "sound_tokenizer": acfg,
        },
        "safetensors_headers": {
            "transformer": transformer_st,
            "vae": vae_st,
            "vision_encoder": ve_st,
            "sound_tokenizer": sound_st,
        },
        "kv_cache_budget": compute_exact_kv_budget(tcfg) if tcfg else None,
        "component_weight_totals_gib": {
            "transformer": transformer_st.get("total_file_gib"),
            "vae": vae_st.get("total_file_gib"),
            "vision_encoder": ve_st.get("total_file_gib"),
            "sound_tokenizer": sound_st.get("total_file_gib"),
            "sum_safetensors_gib": round(sum(
                x.get("total_file_gib", 0.0)
                for x in (transformer_st, vae_st, ve_st, sound_st)
            ), 4),
        },
        "sibling_cosmos_caches": inspect_sibling_cosmos_caches(),
    }

    text = json.dumps(report, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {out_p} ({len(text)} bytes)")

    print(json.dumps({
        "component_weight_totals_gib": report["component_weight_totals_gib"],
        "transformer_params_B": transformer_st.get("total_params_billions"),
        "transformer_dtypes": transformer_st.get("dtype_counts"),
        "transformer_group_stats": transformer_st.get("group_stats"),
        "transformer_layer0": transformer_st.get("sample_layer_tensors"),
        "transformer_non_layer_head": transformer_st.get("non_layer_tensors")[:40],
        "vae_params_B": vae_st.get("total_params_billions"),
        "vae_dtypes": vae_st.get("dtype_counts"),
        "vae_num_tensors": vae_st.get("num_tensors"),
        "vision_encoder_params_B": ve_st.get("total_params_billions"),
        "vision_encoder_dtypes": ve_st.get("dtype_counts"),
        "sound_tokenizer_params_B": sound_st.get("total_params_billions"),
        "sound_tokenizer_dtypes": sound_st.get("dtype_counts"),
        "kv_cache_budget": report["kv_cache_budget"],
        "sibling_summary": {
            k: {sk: v[sk] for sk in ("present", "total_gib", "transformer_config_summary") if sk in v}
            for k, v in report["sibling_cosmos_caches"].items()
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
