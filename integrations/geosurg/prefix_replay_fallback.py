#!/usr/bin/env python3
"""GeoSurg PrefixReplayFallback — SYNTHETIC-ONLY deterministic replay contract.

geosurg_miccai2027 has no runnable workload artifact (no checkpoint, no env,
no eval entry point), so BranchRT cannot run a real GeoSurg experiment. This
module defines the *contract* a future real adapter must satisfy, exercised
on a deterministic synthetic latent so the harness plumbing is testable now.

Contract (what a real adapter would implement):
  1. ``encode_prefix(frames) -> latent [P, D]`` from a clean observation
     prefix. Synthetic: seeded generator.
  2. ``step(latent, action) -> latent'`` — action-conditioned state update.
     Synthetic: fixed linear map + action projection, all seeded.
  3. ``score(latent, goal_latent) -> float`` — planning cost.
     Synthetic: L1 distance (matches the program's goal-distance convention).
  4. ``disagree(latent, live_latent) -> float`` — monitor margin between the
     rolled state and a fresh encoding. Synthetic: cosine distance.

Everything is seeded by ``(prefix_seed, episode_id)`` so replays are
bitwise reproducible on any host with no GPU.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

SYNTHETIC_ONLY = True  # hard label; must appear in every emitted payload


@dataclass
class PrefixReplayFallback:
    """Deterministic synthetic stand-in for a GeoSurg latent state."""

    latent_dim: int = 192
    action_dim: int = 7
    prefix_seed: int = 0
    _rng: np.random.Generator = field(init=False, repr=False)
    _W: np.ndarray = field(init=False, repr=False)  # latent transition [D,D]
    _B: np.ndarray = field(init=False, repr=False)  # action map [A,D]

    def __post_init__(self) -> None:
        g = np.random.default_rng(self.prefix_seed)
        # Fixed per-seed linear dynamics; spectral radius <1 for stability.
        self._W = g.standard_normal((self.latent_dim, self.latent_dim)).astype(np.float32)
        self._W *= 0.9 / np.linalg.norm(self._W, ord=2)
        self._B = g.standard_normal((self.action_dim, self.latent_dim)).astype(np.float32)
        self._B /= np.sqrt(self.latent_dim)

    def encode_prefix(self, episode_id: int, prefix_len: int = 4) -> np.ndarray:
        """[P, D] synthetic latent prefix for ``episode_id``."""
        g = np.random.default_rng((self.prefix_seed << 16) ^ episode_id)
        return g.standard_normal((prefix_len, self.latent_dim)).astype(np.float32)

    def step(self, latent: np.ndarray, action: np.ndarray) -> np.ndarray:
        """One action-conditioned latent update. latent [...,D], action [...,A]."""
        a = np.asarray(action, dtype=np.float32)
        return np.asarray(latent, dtype=np.float32) @ self._W.T + a @ self._B

    @staticmethod
    def score(latent: np.ndarray, goal_latent: np.ndarray) -> np.ndarray:
        """L1 goal distance, the same convention the planner contract uses."""
        return np.abs(np.asarray(latent) - np.asarray(goal_latent)).sum(axis=-1)

    @staticmethod
    def disagree(rolled: np.ndarray, live: np.ndarray) -> float:
        """Cosine distance between rolled state and a fresh live encoding."""
        a = np.asarray(rolled, dtype=np.float64).ravel()
        b = np.asarray(live, dtype=np.float64).ravel()
        return float(1.0 - (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    def rollout(self, episode_id: int, actions: np.ndarray) -> np.ndarray:
        """Replay: prefix last frame latent, then step under ``actions`` [T,A]."""
        prefix = self.encode_prefix(episode_id)
        z = prefix[-1]
        out = [z]
        for t in range(actions.shape[0]):
            z = self.step(z, actions[t])
            out.append(z)
        return np.stack(out, axis=0)  # [T+1, D]


def self_check() -> dict:
    """Determinism + contract smoke; runs anywhere, no GPU."""
    fb = PrefixReplayFallback()
    acts = np.random.default_rng(7).uniform(-1, 1, (9, fb.action_dim)).astype(np.float32)
    r1 = fb.rollout(3, acts)
    r2 = fb.rollout(3, acts)
    r3 = PrefixReplayFallback(prefix_seed=1).rollout(3, acts)
    deterministic = bool(np.array_equal(r1, r2))
    seed_changes = bool(not np.array_equal(r1, r3))
    goal = fb.encode_prefix(99)[-1]
    scores = fb.score(r1, goal)
    payload = {
        "synthetic_only": SYNTHETIC_ONLY,
        "adapter": "geosurg_prefix_replay_fallback",
        "deterministic": deterministic,
        "seed_sensitivity": seed_changes,
        "rollout_shape": list(r1.shape),
        "score_shape": list(scores.shape),
        "disagree_self": fb.disagree(r1[-1], r1[-1]),
        "pass": deterministic and seed_changes,
    }
    return payload


if __name__ == "__main__":
    print(json.dumps(self_check(), indent=2))
