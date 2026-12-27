"""Job-side model hook for run_invariance.py --mode rollout.

Staged to Isambard next to the job; ``--model-hook`` points at
``path/to/model_hook.py:load_wm``. It owns the research-repo-specific
loading glue so ``run_invariance.py`` stays repo-agnostic.

Edit ONLY the ``load_wm`` body to match the actual RoboJEPA checkpoint
loader in the read-only research repo; keep the signature.
"""
from __future__ import annotations

from typing import Any


def load_wm(checkpoint_path: str, device: str = "cuda") -> Any:
    """Return a model exposing ``predict(obs, actions) -> tensor|dict``.

    Expected (adjust to the real API once run on the cluster): the RoboJEPA
    world model loaded from ``cooldown_22m_150k.pth.tar`` with modules
    already imported — ``run_invariance`` imports the repo's modules.py /
    world_model.py via importlib *before* calling this hook, so plain
    ``import`` of repo code works here if sys.path is set by the job.
    """
    import torch  # noqa: F401

    raise NotImplementedError(
        "load_wm must be bound to the repo's checkpoint loader before the "
        "rollout leg runs; parity leg does not need it."
    )
