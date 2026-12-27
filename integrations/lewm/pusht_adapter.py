#!/usr/bin/env python3
"""BranchRT adapter for the LeWM PushT world model (read-only research repo).

Inspect-before-run contract: the local workspace may contain
``runs/checkpoints/lewm/config.json`` that is actually a *DROID* config
(``action_encoder.input_dim == 35``), not PushT. Loading that config with
PushT action tensors would silently mis-shape the action embedder, so this
adapter validates checkpoint/config identity *first* and refuses mismatches.

Usage::

    from integrations.lewm.pusht_adapter import LeWMPushTAdapter, ConfigMismatch

    ad = LeWMPushTAdapter(".../data_pusht/checkpoints/pusht/lewm")
    info = ad.inspect()          # pure-Python; safe anywhere
    model = ad.load(device="cpu")  # GPU allowed but not required for guard

``inspect()`` never imports torch/hydra, so identity checks run on any host
(spark, login node). ``load()`` delegates to the research repo's own loader
(``pusht_dg/pusht_common.py::load_pretrained_lewm``) resolved by path so the
repo stays read-only.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, Optional

# Identity a PushT LeWM config must satisfy. Anything else is refused.
PUSHT_ACTION_INPUT_DIM = 10          # 5 sub-steps x 2D displacement
PUSHT_EMB_DIM = 192
PUSHT_NUM_FRAMES = 3
PUSHT_ACTION_TARGET = "stable_worldmodel.wm.lewm.module.Embedder"
PUSHT_MODEL_TARGET = "stable_worldmodel.wm.lewm.LeWM"

# Known-mismatch signature: the DROID config leaked into the lewm ckpt dir.
DROID_ACTION_INPUT_DIM = 35


class ConfigMismatch(RuntimeError):
    """Raised when a checkpoint dir's config.json is not the PushT identity."""


def _get(d: Dict[str, Any], *keys: str) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


class LeWMPushTAdapter:
    """Validate-then-load wrapper around the released pusht/lewm checkpoint."""

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.dir = Path(checkpoint_dir)
        self.config_path = self.dir / "config.json"
        self.weights_path = self.dir / "weights.pt"

    # -- identity inspection (no torch, safe on login nodes / spark) ---------

    def inspect(self) -> Dict[str, Any]:
        """Return identity facts + verdict without loading weights."""
        info: Dict[str, Any] = {
            "checkpoint_dir": str(self.dir),
            "config_exists": self.config_path.exists(),
            "weights_exist": self.weights_path.exists(),
            "is_pusht": False,
            "mismatches": [],
        }
        if not self.config_path.exists():
            info["mismatches"].append("config.json missing")
            return info
        cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
        checks = {
            "target_is_lewm": _get(cfg, "_target_") == PUSHT_MODEL_TARGET,
            "action_encoder_target": _get(cfg, "action_encoder", "_target_") == PUSHT_ACTION_TARGET,
            "action_input_dim": _get(cfg, "action_encoder", "input_dim") == PUSHT_ACTION_INPUT_DIM,
            "predictor_num_frames": _get(cfg, "predictor", "num_frames") == PUSHT_NUM_FRAMES,
            "predictor_input_dim": _get(cfg, "predictor", "input_dim") == PUSHT_EMB_DIM,
            "weights_present": self.weights_path.exists(),
        }
        info["checks"] = checks
        info["action_input_dim_seen"] = _get(cfg, "action_encoder", "input_dim")
        if info["action_input_dim_seen"] == DROID_ACTION_INPUT_DIM:
            info["mismatches"].append(
                "action_encoder.input_dim=35 -> DROID config, not PushT (expected 10)"
            )
        info["mismatches"].extend(k for k, ok in checks.items() if not ok)
        info["is_pusht"] = all(checks.values())
        return info

    def assert_pusht(self) -> None:
        info = self.inspect()
        if not info["is_pusht"]:
            raise ConfigMismatch(
                f"{self.dir} failed PushT identity check: {info['mismatches']}"
            )

    # -- loading (delegates to the repo's own loader, by path) ---------------

    def load(
        self,
        loader_path: str | Path,
        device: str = "cpu",
    ) -> Any:
        """Validate identity, then load via repo ``pusht_common.load_pretrained_lewm``.

        ``loader_path`` is the path to the research repo's
        ``pusht_dg/pusht_common.py`` — supplied explicitly so this adapter
        never assumes repo layout.
        """
        self.assert_pusht()
        spec = importlib.util.spec_from_file_location("lewm_pusht_common", str(loader_path))
        if spec is None or spec.loader is None:
            raise FileNotFoundError(loader_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        # The repo loader resolves ckpt under <cache_dir>/checkpoints/<name>;
        # hand it the grandparent cache root and the ckpt name.
        cache_root = self.dir.parent.parent
        name = self.dir.relative_to(cache_root / "checkpoints") if (
            cache_root / "checkpoints"
        ) in self.dir.parents else self.dir.name
        return mod.load_pretrained_lewm(ckpt_name=str(name), cache_dir=cache_root, device=device)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="LeWM PushT config-identity check")
    ap.add_argument("checkpoint_dir")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    info = LeWMPushTAdapter(args.checkpoint_dir).inspect()
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print("PUSHT-OK" if info["is_pusht"] else f"REFUSED: {info['mismatches']}")
    return 0 if info["is_pusht"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
