"""Contract, determinism, chunk-invariance, and native WorldEngine tests for JepaWmNativeAdapter."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_BRANCHRT_PY = _REPO_ROOT / "crates" / "branchrt-py" / "python"
_VJEPA_DIR = Path(__file__).resolve().parents[1]

for _p in (_BRANCHRT_PY, _VJEPA_DIR):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import branchrt  # noqa: E402
from branchrt import StateSchemaSpec, WorldEngine  # noqa: E402
from jepa_wm_native_adapter import (  # noqa: E402
    _TORCH_AVAILABLE,
    JepaWmNativeAdapter,
    _PurePythonLinearResidualPredictor,
    _rank_fp32_lowest_index,
    main as adapter_cli_main,
    run_direct_rollout,
)

if _TORCH_AVAILABLE:
    import torch
    from jepa_wm_rollout_check import JepaWmDroidPredictor


native = pytest.mark.skipif(
    not branchrt._NATIVE_AVAILABLE,
    reason="branchrt._native not built in this environment",
)


def test_protocol_completeness_and_honest_capabilities():
    adapter = JepaWmNativeAdapter(synthetic=True, device="cpu", dtype="fp32")
    assert adapter.model_id == "jepa-wm-droid-synthetic"

    for method_name in (
        "capabilities",
        "estimate_footprint",
        "encode",
        "fork_meta",
        "step_batch",
        "score_batch",
    ):
        assert callable(getattr(adapter, method_name, None))

    caps = adapter.capabilities()
    assert caps["action_dim"] == 7
    assert caps["host_sync_ops_per_step"] == 0
    assert caps["supports_prefix_share"] is True
    assert caps["supports_uncertainty"] is False
    assert caps["mode"] == "synthetic_test"
    assert caps["real_checkpoint_loaded"] is False
    assert caps["model_id"] == "jepa-wm-droid-synthetic"

    # Fail-closed construction guards: never silently guess or fall back.
    with pytest.raises(ValueError, match="silent fallback"):
        JepaWmNativeAdapter()
    with pytest.raises(ValueError, match="both"):
        JepaWmNativeAdapter(checkpoint_path="dummy.pth.tar", synthetic=True)
    with pytest.raises(FileNotFoundError):
        JepaWmNativeAdapter(checkpoint_path=_VJEPA_DIR / "does_not_exist.pth.tar", device="cpu")


def test_estimate_footprint_scales_with_dims_dtype_and_chunk():
    a_fp32 = JepaWmNativeAdapter(
        synthetic=True, device="cpu", dtype="fp32", num_patches=8, embed_dim=32
    )
    a_bf16 = JepaWmNativeAdapter(
        synthetic=True, device="cpu", dtype="bf16", num_patches=8, embed_dim=32
    )

    f_full = a_fp32.estimate_footprint(
        {"num_candidates": 8, "chunk_size": None, "storage_dtype": "f32"}
    )
    f_chunk = a_fp32.estimate_footprint(
        {"num_candidates": 8, "chunk_size": 3, "storage_dtype": "f32"}
    )
    f_bf16 = a_bf16.estimate_footprint(
        {"num_candidates": 8, "chunk_size": 3, "storage_dtype": "bf16"}
    )

    expected_per_cand_fp32 = 8 * 32 * 4 + 7 * 4
    expected_per_cand_bf16 = 8 * 32 * 2 + 7 * 4
    assert f_full["per_candidate_bytes"] == expected_per_cand_fp32
    assert f_chunk["per_candidate_bytes"] == expected_per_cand_fp32
    assert f_full["cow_mutable_bytes"] == expected_per_cand_fp32 * 8
    assert f_chunk["cow_mutable_bytes"] == expected_per_cand_fp32 * 3
    assert f_full["fixed_bytes"] == f_chunk["fixed_bytes"]
    assert f_full["fixed_bytes"] > 0
    assert f_bf16["per_candidate_bytes"] == expected_per_cand_bf16
    assert f_bf16["fixed_bytes"] < f_full["fixed_bytes"]


def test_parent_non_mutation_and_prefix_sharing_after_fork():
    adapter = JepaWmNativeAdapter(synthetic=True, device="cpu", dtype="fp32")
    ctx = {"seed": 17, "horizon": 3, "storage_dtype": "f32"}
    parent = adapter.encode([("obs", "f32", [8, 32])], ctx)
    parent_keys_before = set(parent.keys())
    parent_latent_ref = parent["latent"]
    parent_latent_snapshot = (
        parent_latent_ref.clone() if _TORCH_AVAILABLE else parent_latent_ref
    )

    branches = adapter.fork_meta(parent, 5)
    assert len(branches) == 5

    # Parent remains unmutated and shares root latent reference without copying.
    assert set(parent.keys()) == parent_keys_before
    assert parent["step"] == 0
    assert parent["frozen"] is True
    assert "candidate_index" not in parent

    for idx, br in enumerate(branches):
        assert br["candidate_index"] == idx
        assert br["step"] == 0
        assert br["frozen"] is False
        assert br["latent"] is parent_latent_ref

    # Stepping branches must not mutate parent or its root latent tensor.
    next_branches, metrics = adapter.step_batch(branches, ("action", "f32", [7]), ctx)
    assert len(next_branches) == 5
    assert metrics["step_calls"] == 5
    assert metrics["host_copy_bytes"] == 0
    assert metrics["host_sync_ops"] == 0
    assert metrics["duration_ns"] > 0

    assert parent["step"] == 0
    assert parent["latent"] is parent_latent_ref
    if _TORCH_AVAILABLE:
        assert torch.equal(parent["latent"], parent_latent_snapshot)


def test_determinism_action_sensitivity_and_score_finiteness():
    adapter = JepaWmNativeAdapter(synthetic=True, device="cpu", dtype="fp32")

    run_a = run_direct_rollout(adapter, num_candidates=6, horizon=3, chunk_size=None, seed=99)
    run_b = run_direct_rollout(adapter, num_candidates=6, horizon=3, chunk_size=None, seed=99)
    assert run_a["scores"] == run_b["scores"]
    assert run_a["ranked_indices"] == run_b["ranked_indices"]
    assert run_a["uncertainties"] is None
    assert run_a["step_calls"] == 18
    assert run_a["host_copy_bytes"] == 0
    assert run_a["host_sync_ops"] == 0

    # Action sensitivity: distinct candidate indices produce distinct latents & scores.
    ctx = {"seed": 99, "horizon": 2}
    root = adapter.encode([("obs", "f32", [8, 32])], ctx)
    branches = adapter.fork_meta(root, 4)
    stepped, _ = adapter.step_batch(branches, ("action", "f32", [7]), ctx)
    if _TORCH_AVAILABLE:
        diffs = [
            float((stepped[0]["latent"] - stepped[i]["latent"]).abs().max().item())
            for i in range(1, 4)
        ]
        assert all(d > 1e-4 for d in diffs), diffs
    assert len(set(round(s, 7) for s in run_a["scores"])) > 1

    # Score finiteness across L1, L2, and MSE objectives.
    for objective in ("mean_neg_l1", "l2", "neg_mse_last_step"):
        scored = adapter.score_batch(stepped, "goal_0", objective)
        assert scored["uncertainties"] is None
        assert len(scored["scores"]) == 4
        assert all(isinstance(v, float) and math.isfinite(v) for v in scored["scores"])
        assert all(v <= 0.0 for v in scored["scores"])

    # Lowest-index tie breaking.
    assert _rank_fp32_lowest_index([-1.0, -0.5, -0.5, -2.0]) == [1, 2, 0, 3]


@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_chunk_size_invariance_synthetic_and_droid_architecture(dtype: str):
    adapter = JepaWmNativeAdapter(synthetic=True, device="cpu", dtype=dtype)
    res_none = run_direct_rollout(adapter, num_candidates=8, horizon=3, chunk_size=None, seed=42)
    res_c3 = run_direct_rollout(adapter, num_candidates=8, horizon=3, chunk_size=3, seed=42)
    res_c1 = run_direct_rollout(adapter, num_candidates=8, horizon=3, chunk_size=1, seed=42)

    max_diff_3 = max(abs(a - b) for a, b in zip(res_none["scores"], res_c3["scores"]))
    max_diff_1 = max(abs(a - b) for a, b in zip(res_none["scores"], res_c1["scores"]))
    assert max_diff_3 <= 1e-5
    assert max_diff_1 <= 1e-5
    assert res_none["ranked_indices"] == res_c3["ranked_indices"]
    assert res_none["ranked_indices"] == res_c1["ranked_indices"]

    # Also verify a tiny JepaWmDroidPredictor passed via predictor=... matches the contract.
    if _TORCH_AVAILABLE:
        torch.manual_seed(7)
        mini_droid = JepaWmDroidPredictor(
            encoder_embed_dim=64,
            predictor_embed_dim=64,
            action_dim=7,
            depth=2,
            num_heads=4,
        )
        droid_adapter = JepaWmNativeAdapter(
            predictor=mini_droid, device="cpu", dtype=dtype, num_patches=4
        )
        assert droid_adapter.capabilities()["mode"] == "synthetic_test"
        assert droid_adapter.capabilities()["real_checkpoint_loaded"] is False
        d_full = run_direct_rollout(droid_adapter, num_candidates=5, horizon=2, chunk_size=None, seed=11)
        d_chunk = run_direct_rollout(droid_adapter, num_candidates=5, horizon=2, chunk_size=2, seed=11)
        assert max(abs(a - b) for a, b in zip(d_full["scores"], d_chunk["scores"])) <= 1e-4
        assert d_full["top1_idx"] == d_chunk["top1_idx"]


def test_pure_python_fallback_predictor_contract():
    py_pred = _PurePythonLinearResidualPredictor(encoder_embed_dim=8, action_dim=7, init_seed=5)
    adapter = JepaWmNativeAdapter(predictor=py_pred, num_patches=2, dtype="fp32")
    assert adapter.capabilities()["mode"] == "synthetic_test"
    assert adapter.capabilities()["device"] == "python"

    r_full = run_direct_rollout(adapter, num_candidates=5, horizon=2, chunk_size=None, seed=12)
    r_chunk = run_direct_rollout(adapter, num_candidates=5, horizon=2, chunk_size=2, seed=12)
    assert r_full["scores"] == r_chunk["scores"]
    assert r_full["ranked_indices"] == r_chunk["ranked_indices"]
    assert r_full["host_copy_bytes"] == 0
    assert r_full["host_sync_ops"] == 0


def test_world_engine_native_gating_when_unbuilt(monkeypatch):
    import branchrt.api as api_mod

    adapter = JepaWmNativeAdapter(synthetic=True, device="cpu", dtype="fp32")
    monkeypatch.setattr(api_mod, "_NATIVE_AVAILABLE", False)
    monkeypatch.setattr(api_mod, "CallbackEngine", None)
    with pytest.raises(RuntimeError, match="not built"):
        WorldEngine(adapter, backend="native")


@native
def test_world_engine_native_backend_integration():
    adapter = JepaWmNativeAdapter(synthetic=True, device="cpu", dtype="fp32")
    we = WorldEngine(
        adapter,
        state_schema=StateSchemaSpec.vjepa2_ac(dtype="bf16"),
        memory_budget=64 << 20,
        backend="native",
    )
    caps = we.capabilities()
    assert caps["mode"] == "native_callback"
    assert caps["supports_native_callback_rollout"] is True
    assert caps["native_extension_available"] is True

    root = we.encode([("obs", "f32", [8, 32])])
    branches = we.fork(root, count=8)
    out_full = we.rollout(branches, [[0.0] * 7] * 8, horizon=3, chunk_size=None, seed=42)
    out_chunked = we.rollout(branches, [[0.0] * 7] * 8, horizon=3, chunk_size=3, seed=42)

    assert out_full["status"] == "completed"
    assert out_full["zero_leak"] is True
    assert out_chunked["zero_leak"] is True
    assert out_full["host_copy_bytes"] == 0
    assert out_full["host_sync_ops"] == 0
    assert out_full["step_calls"] == 24
    assert out_chunked["step_calls"] == 24

    scores_full = [f["score_fp32"] for f in out_full["futures"]]
    scores_chunked = [f["score_fp32"] for f in out_chunked["futures"]]
    assert max(abs(a - b) for a, b in zip(scores_full, scores_chunked)) <= 1e-5

    ranked_full = we.rank(out_full, top_k=3)
    ranked_chunked = we.rank(out_chunked, top_k=3)
    assert [r["candidate_idx"] for r in ranked_full["ranked"]] == [
        r["candidate_idx"] for r in ranked_chunked["ranked"]
    ]


def test_cli_self_test_and_missing_checkpoint(tmp_path: Path, capsys):
    out_self = tmp_path / "self_test.json"
    rc = adapter_cli_main(["--self-test", "--device", "cpu", "--out", str(out_self)])
    assert rc == 0
    report = json.loads(out_self.read_text(encoding="utf-8"))
    assert report["status"] == "ok"
    assert report["capabilities"]["mode"] == "synthetic_test"
    assert report["capabilities"]["real_checkpoint_loaded"] is False
    assert report["direct_protocol"]["top1_match"] is True
    assert report["direct_protocol"]["host_copy_bytes"] == 0
    assert report["direct_protocol"]["host_sync_ops"] == 0

    out_skip = tmp_path / "missing_ckpt.json"
    rc2 = adapter_cli_main(
        ["--checkpoint", str(tmp_path / "nonexistent.pth.tar"), "--out", str(out_skip)]
    )
    assert rc2 == 0
    skip_report = json.loads(out_skip.read_text(encoding="utf-8"))
    assert skip_report["status"] == "skipped_missing_checkpoint"
    _ = capsys.readouterr()
