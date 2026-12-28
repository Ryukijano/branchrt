#!/usr/bin/env python3
"""Read-only checkpoint inspection for facebook/jepa-wms jepa_wm_droid.pth.tar.

Loads checkpoint metadata strictly on CPU with ``weights_only=True`` first
(falling back only if explicitly allowed), records exact state-dict keys,
tensor shapes, dtypes, layer counts, hidden/head dimensions, action/state/
extrinsics projections, and parameter counts without modifying the checkpoint.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import torch


DEFAULT_CKPT = (
    "~/.cache/huggingface/hub/models--facebook--jepa-wms/snapshots/"
    "9b9c41ef249466630dbf1a20e78391865d07b3b9/jepa_wm_droid.pth.tar"
)


def strip_module_prefix(key: str) -> str:
    return key[len("module."):] if key.startswith("module.") else key


def infer_head_count_candidates(hidden_dim: int) -> List[Dict[str, int]]:
    out = []
    for head_dim in (32, 64, 80, 96, 128):
        if hidden_dim % head_dim == 0:
            out.append({"num_heads": hidden_dim // head_dim, "head_dim": head_dim})
    return out


def inspect_checkpoint(ckpt_path: Path) -> Dict[str, Any]:
    real_path = ckpt_path.resolve()
    file_size = real_path.stat().st_size

    load_mode = "weights_only=True"
    try:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    except Exception as exc:
        return {
            "error": f"weights_only=True failed: {type(exc).__name__}: {exc}",
            "checkpoint_path": str(ckpt_path),
            "realpath": str(real_path),
            "file_size_bytes": file_size,
        }

    report: Dict[str, Any] = {
        "checkpoint_path": str(ckpt_path),
        "realpath": str(real_path),
        "file_size_bytes": file_size,
        "file_size_gib": round(file_size / (1024 ** 3), 4),
        "load_mode": load_mode,
        "torch_version": torch.__version__,
        "top_level_keys": list(ckpt.keys()) if isinstance(ckpt, dict) else [type(ckpt).__name__],
    }

    if isinstance(ckpt, dict):
        if "epoch" in ckpt:
            report["epoch"] = ckpt["epoch"]
        if "scaler" in ckpt and isinstance(ckpt["scaler"], dict):
            report["scaler"] = {k: str(v) for k, v in ckpt["scaler"].items()}
        if "opt" in ckpt and isinstance(ckpt["opt"], dict):
            pgs = ckpt["opt"].get("param_groups", [])
            report["optimizer_param_groups_count"] = len(pgs)
            if pgs:
                report["optimizer_param_group0_keys"] = sorted(pgs[0].keys())
                report["optimizer_lr_group0"] = pgs[0].get("lr")
                report["optimizer_weight_decay_group0"] = pgs[0].get("weight_decay")
            report["optimizer_state_entries"] = len(ckpt["opt"].get("state", {}))

    # Inspect all tensor-containing sub-dicts (e.g. 'predictor', 'encoder', 'target_encoder').
    subdicts: Dict[str, Dict[str, torch.Tensor]] = {}
    if isinstance(ckpt, dict):
        for k, v in ckpt.items():
            if isinstance(v, dict) and v and all(isinstance(t, torch.Tensor) for t in v.values()):
                subdicts[k] = v

    report["tensor_subdicts"] = {}
    for name, sd in subdicts.items():
        tensors_info: List[Dict[str, Any]] = []
        total_params = 0
        total_bytes = 0
        dtype_counts: Counter[str] = Counter()
        block_indices = set()
        non_block_keys: List[Dict[str, Any]] = []
        block0_keys: List[Dict[str, Any]] = []

        for raw_k, t in sd.items():
            k = strip_module_prefix(raw_k)
            numel = int(t.numel())
            nbytes = int(t.numel() * t.element_size())
            total_params += numel
            total_bytes += nbytes
            dtype_str = str(t.dtype)
            dtype_counts[dtype_str] += 1
            entry = {
                "key": raw_k,
                "canonical_key": k,
                "shape": list(t.shape),
                "dtype": dtype_str,
                "numel": numel,
                "bytes": nbytes,
            }
            tensors_info.append(entry)
            m = re.search(r"blocks\.(\d+)\.", k)
            if m:
                idx = int(m.group(1))
                block_indices.add(idx)
                if idx == 0:
                    block0_keys.append(entry)
            else:
                non_block_keys.append(entry)

        # Detect projections & special flags from tensor keys/shapes.
        key_names = [e["canonical_key"] for e in tensors_info]
        has_action = any("action" in k.lower() for k in key_names)
        has_state = any("state" in k.lower() for k in key_names)
        has_extrinsics = any("extrinsic" in k.lower() for k in key_names)
        has_pos_embed = any("pos_embed" in k.lower() for k in key_names)
        has_qkv_bias = any("attn.qkv.bias" in k for k in key_names)
        has_qk_norm = any(("q_norm" in k or "k_norm" in k or "norm_q" in k or "norm_k" in k) for k in key_names)
        has_rope_buffer = any("rope" in k.lower() or "inv_freq" in k.lower() for k in key_names)
        has_swiglu = any("w1" in k or "w2" in k or "w3" in k or "gate_proj" in k for k in key_names)
        has_gelu_mlp = any("mlp.fc1" in k and "mlp.fc2" in k for k in key_names)

        arch: Dict[str, Any] = {
            "num_blocks": (max(block_indices) + 1) if block_indices else 0,
            "block_indices_contiguous": sorted(block_indices) == list(range(len(block_indices))),
            "has_action_proj": has_action,
            "has_state_proj": has_state,
            "has_extrinsics_proj": has_extrinsics,
            "has_pos_embed": has_pos_embed,
            "has_qkv_bias": has_qkv_bias,
            "has_qk_norm": has_qk_norm,
            "has_rope_buffer": has_rope_buffer,
            "mlp_type": "swiglu_or_gated" if has_swiglu else ("two_layer_fc1_fc2" if has_gelu_mlp else "unknown"),
        }

        # Extract exact dimensions where keys match standard ViT / AC predictor names.
        by_key = {e["canonical_key"]: e["shape"] for e in tensors_info}
        if "predictor_embed.weight" in by_key:
            s = by_key["predictor_embed.weight"]
            arch["predictor_hidden_dim"] = s[0]
            arch["encoder_embed_dim"] = s[1]
            arch["head_candidates_from_hidden_dim"] = infer_head_count_candidates(s[0])
        if "predictor_proj.weight" in by_key:
            s = by_key["predictor_proj.weight"]
            arch["predictor_proj_out_dim"] = s[0]
            arch["predictor_proj_in_dim"] = s[1]
        for proj_name in ("action_encoder", "state_encoder", "extrinsics_encoder"):
            wk = f"{proj_name}.weight"
            bk = f"{proj_name}.bias"
            if wk in by_key:
                arch[proj_name] = {
                    "weight_shape": by_key[wk],
                    "bias_shape": by_key.get(bk),
                    "in_dim": by_key[wk][1] if len(by_key[wk]) == 2 else None,
                    "out_dim": by_key[wk][0] if len(by_key[wk]) == 2 else None,
                }
        if "predictor_blocks.0.attn.qkv.weight" in by_key:
            s = by_key["predictor_blocks.0.attn.qkv.weight"]
            arch["qkv_weight_shape"] = s
            arch["attn_qkv_out_dim"] = s[0]
            arch["attn_in_dim"] = s[1]
        if "predictor_blocks.0.mlp.fc1.weight" in by_key:
            s = by_key["predictor_blocks.0.mlp.fc1.weight"]
            arch["mlp_fc1_shape"] = s
            arch["mlp_ratio"] = round(s[0] / s[1], 4) if s[1] else None
        if "predictor_blocks.0.mlp.w1.weight" in by_key:
            s = by_key["predictor_blocks.0.mlp.w1.weight"]
            arch["mlp_w1_shape"] = s
            arch["mlp_ratio_per_branch"] = round(s[0] / s[1], 4) if s[1] else None

        # Per-category param breakdown
        cat_params: Dict[str, int] = defaultdict(int)
        for e in tensors_info:
            ck = e["canonical_key"]
            if ck.startswith("predictor_blocks."):
                if ".attn." in ck:
                    cat = "blocks.attn"
                elif ".mlp." in ck:
                    cat = "blocks.mlp"
                else:
                    cat = "blocks.norms_other"
            else:
                cat = ck.split(".")[0]
            cat_params[cat] += e["numel"]

        # Check finite/norm statistics? Skip heavy scans, keep read-only header/metadata fast.
        report["tensor_subdicts"][name] = {
            "num_tensors": len(tensors_info),
            "total_params": total_params,
            "total_params_millions": round(total_params / 1e6, 3),
            "total_weight_bytes": total_bytes,
            "total_weight_mib": round(total_bytes / (1024 ** 2), 3),
            "dtype_counts": dict(dtype_counts),
            "inferred_architecture": arch,
            "param_breakdown": dict(sorted(cat_params.items())),
            "non_block_tensors": non_block_keys,
            "block0_tensors": block0_keys,
            "all_tensor_keys_shapes": [
                {"key": e["key"], "shape": e["shape"], "dtype": e["dtype"]}
                for e in tensors_info
            ],
        }

    # Note checkpoint identity summary
    pred = report["tensor_subdicts"].get("predictor")
    if pred:
        a = pred["inferred_architecture"]
        report["summary_note"] = (
            "Checkpoint contains ONLY predictor weights (plus optimizer/scaler/epoch); "
            "frozen V-JEPA 2 ViT encoder weights are NOT stored in this tarball."
            if "encoder" not in report["tensor_subdicts"]
            else "Checkpoint contains encoder and predictor."
        )
        # Check exact DROID V-JEPA 2-AC signature
        act = a.get("action_encoder")
        st = a.get("state_encoder")
        ext = a.get("extrinsics_encoder")
        report["vjepa2_ac_droid_signature"] = {
            "has_action_encoder": act is not None,
            "action_in_dim": act["in_dim"] if act else None,
            "has_state_encoder": st is not None,
            "state_in_dim": st["in_dim"] if st else None,
            "has_extrinsics_encoder": ext is not None,
            "extrinsics_in_dim": ext["in_dim"] if ext else None,
            "tokens_per_temporal_unit_if_16x16_grid": (
                256 + (1 if act else 0) + (1 if st else 0) + (1 if ext else 0)
            ),
            "is_jepa_wm_droid_match": (
                act is not None and st is not None and ext is not None
            ),
        }

    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect jepa_wm_droid.pth.tar (read-only)")
    ap.add_argument("--ckpt", default=os.path.expanduser(DEFAULT_CKPT))
    ap.add_argument("--out", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    ckpt_path = Path(os.path.expanduser(args.ckpt))
    if not ckpt_path.exists():
        print(f"ERROR: checkpoint not found: {ckpt_path}", file=sys.stderr)
        return 1

    rep = inspect_checkpoint(ckpt_path)
    text = json.dumps(rep, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {out_p} ({len(text)} bytes)")
    # Print compact summary to stdout
    pred = rep.get("tensor_subdicts", {}).get("predictor", {})
    print(json.dumps({
        "file_size_gib": rep.get("file_size_gib"),
        "load_mode": rep.get("load_mode"),
        "top_level_keys": rep.get("top_level_keys"),
        "epoch": rep.get("epoch"),
        "subdicts": list(rep.get("tensor_subdicts", {}).keys()),
        "predictor_params_M": pred.get("total_params_millions"),
        "predictor_weight_mib": pred.get("total_weight_mib"),
        "dtype_counts": pred.get("dtype_counts"),
        "inferred_architecture": pred.get("inferred_architecture"),
        "param_breakdown": pred.get("param_breakdown"),
        "non_block_tensors": pred.get("non_block_tensors"),
        "block0_tensors": pred.get("block0_tensors"),
        "vjepa2_ac_droid_signature": rep.get("vjepa2_ac_droid_signature"),
        "summary_note": rep.get("summary_note"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
