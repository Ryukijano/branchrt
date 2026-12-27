"""External monkeypatch shims for RoboJEPA (research repo stays read-only)."""
from __future__ import annotations

from typing import Any, Optional

from .cached_rope_pose import CachedRotate1D, pose_update_gpu

_ROTATE_CACHE: Optional[CachedRotate1D] = None


def install(modules_module: Any, world_model_module: Any, max_pos: int = 32768) -> None:
    global _ROTATE_CACHE
    if _ROTATE_CACHE is None:
        _ROTATE_CACHE = CachedRotate1D(max_pos=max_pos)

    def _rotate(x, pos, interleave=False):
        return _ROTATE_CACHE.rotate(x, pos, interleave=interleave)

    def _compute_new_pose(pose, action, embodiment_ids=None, embodiment_list=None):
        return pose_update_gpu(pose, action, embodiment_ids, embodiment_list)

    modules_module.rotate_queries_or_keys = _rotate
    world_model_module.compute_new_pose = _compute_new_pose
