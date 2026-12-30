"""Contract, ring-isolation, chunk-invariance, and native WorldEngine tests for LeWmPushTNativeAdapter."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_BRANCHRT_PY = _REPO_ROOT / "crates" / "branchrt-py" / "python"
_LEWM_DIR = Path(__file__).resolve().parents[1]

for _p in (_LEWM_DIR,):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

try:
    import branchrt
except ImportError:
    _bp = str(_BRANCHRT_PY)
    if _bp not in sys.path:
        sys.path.append(_bp)
    import branchrt

from branchrt import StateSchemaSpec, WorldEngine  # noqa: E402
from pusht_adapter import (  # noqa: E402
    DROID_ACTION_INPUT_DIM,
    PUSHT_ACTION_INPUT_DIM,
    PUSHT_ACTION_TARGET,
    PUSHT_EMB_DIM,
    PUSHT_MODEL_TARGET,
    PUSHT_NUM_FRAMES,
    ConfigMismatch,
)
import pusht_native_adapter as lewm_mod  # noqa: E402
from pusht_native_adapter import (  # noqa: E402
    _TORCH_AVAILABLE,
    LEWM_PUSHT_ACTION_DIM,
    LEWM_PUSHT_EMBED_DIM,
    LEWM_PUSHT_HISTORY_SIZE,
    LEWM_PUSHT_TOKENS_PER_FRAME,
    LeWmPushTNativeAdapter,
    _PurePythonLeWmPushTPredictor,
    _rank_fp32_lowest_index,
    main as adapter_cli_main,
    run_direct_rollout,
    verify_ring_isolation,
)

if _TORCH_AVAILABLE:
    import torch


native = pytest.mark.skipif(
    not branchrt._NATIVE_AVAILABLE,
    reason="branchrt._native not built in this environment",
)


def _write_config(ckpt_dir: Path, *, action_input_dim: int, include_weights: bool = True) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "_target_": PUSHT_MODEL_TARGET,
        "action_encoder": {
            "_target_": PUSHT_ACTION_TARGET,
            "input_dim": action_input_dim,
        },
        "predictor": {
            "num_frames": PUSHT_NUM_FRAMES,
            "input_dim": PUSHT_EMB_DIM,
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if include_weights:
        (ckpt_dir / "weights.pt").write_bytes(b"stub-weights")


def test_protocol_completeness_and_honest_capabilities(tmp_path: Path):
    adapter = LeWmPushTNativeAdapter(synthetic=True, device="cpu", dtype="fp32")
    assert adapter.model_id == "lewm-pusht-synthetic"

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
    assert caps["tokens_per_frame"] == LEWM_PUSHT_TOKENS_PER_FRAME == 1
    assert caps["history_size"] == LEWM_PUSHT_HISTORY_SIZE == 3
    assert caps["embed_dim"] == LEWM_PUSHT_EMBED_DIM == 192
    assert caps["action_dim"] == LEWM_PUSHT_ACTION_DIM == 2
    assert caps["host_sync_ops_per_step"] == 0
    assert caps["supports_prefix_share"] is False
    assert caps["supports_uncertainty"] is False
    assert caps["mode"] == "synthetic_test"
    assert caps["real_checkpoint_loaded"] is False
    assert caps["model_id"] == "lewm-pusht-synthetic"
    assert StateSchemaSpec.lewm_pusht().has_shareable_prefix() is False

    # Fail-closed constructor guards.
    with pytest.raises(ValueError, match="silent fallback"):
        LeWmPushTNativeAdapter()
    with pytest.raises(ValueError, match="both"):
        LeWmPushTNativeAdapter(checkpoint_dir=tmp_path, synthetic=True)
    with pytest.raises(ValueError, match="history_size=3"):
        LeWmPushTNativeAdapter(synthetic=True, history_size=4)
    with pytest.raises(ValueError, match="embed_dim=192"):
        LeWmPushTNativeAdapter(synthetic=True, embed_dim=64)
    with pytest.raises(ValueError, match="action_dim=2"):
        LeWmPushTNativeAdapter(synthetic=True, action_dim=7)
    with pytest.raises(FileNotFoundError):
        LeWmPushTNativeAdapter(checkpoint_dir=tmp_path / "missing_ckpt_dir", device="cpu")


def test_non_pusht_config_refused_and_valid_checkpoint_guard(tmp_path: Path):
    # 1. Missing config.json inside an existing dir -> ConfigMismatch.
    empty_dir = tmp_path / "empty_ckpt"
    empty_dir.mkdir(parents=True)
    with pytest.raises(ConfigMismatch, match="config.json missing"):
        LeWmPushTNativeAdapter(checkpoint_dir=empty_dir, device="cpu")

    # 2. DROID config (action_encoder.input_dim == 35) -> strictly refused.
    droid_dir = tmp_path / "droid_lewm"
    _write_config(droid_dir, action_input_dim=DROID_ACTION_INPUT_DIM, include_weights=True)
    with pytest.raises(ConfigMismatch, match="DROID config"):
        LeWmPushTNativeAdapter(checkpoint_dir=droid_dir, device="cpu")

    # 3. Valid PushT config without weights.pt -> refused.
    no_weights_dir = tmp_path / "pusht_no_weights"
    _write_config(no_weights_dir, action_input_dim=PUSHT_ACTION_INPUT_DIM, include_weights=False)
    with pytest.raises(ConfigMismatch, match="weights_present"):
        LeWmPushTNativeAdapter(checkpoint_dir=no_weights_dir, device="cpu")

    # 4. Valid PushT config without loader_path -> fails closed (no silent synthetic fallback).
    pusht_dir = tmp_path / "cache" / "checkpoints" / "pusht" / "lewm"
    _write_config(pusht_dir, action_input_dim=PUSHT_ACTION_INPUT_DIM, include_weights=True)
    with pytest.raises(ValueError, match="loader_path"):
        LeWmPushTNativeAdapter(checkpoint_dir=pusht_dir, device="cpu")

    # 5. Valid PushT config + loader_path loads in real_checkpoint mode.
    if _TORCH_AVAILABLE:
        loader_file = tmp_path / "pusht_common.py"
        loader_file.write_text(
            "import torch\n"
            "import torch.nn as nn\n"
            "class _StubLeWM(nn.Module):\n"
            "    def __init__(self):\n"
            "        super().__init__()\n"
            "        self.proj = nn.Linear(192, 192)\n"
            "    def predict(self, latent_rings, action_rings):\n"
            "        return self.proj(latent_rings) + action_rings.mean(dim=-1, keepdim=True) * 0.01\n"
            "def load_pretrained_lewm(ckpt_name, cache_dir, device='cpu'):\n"
            "    return _StubLeWM().to(device)\n",
            encoding="utf-8",
        )
        real_adapter = LeWmPushTNativeAdapter(
            checkpoint_dir=pusht_dir,
            loader_path=loader_file,
            device="cpu",
            dtype="fp32",
        )
        caps = real_adapter.capabilities()
        assert real_adapter.model_id == "lewm-pusht"
        assert caps["mode"] == "real_checkpoint"
        assert caps["real_checkpoint_loaded"] is True
        assert caps["supports_prefix_share"] is False
        res = run_direct_rollout(real_adapter, num_candidates=4, horizon=2, chunk_size=2, seed=7)
        assert len(res["scores"]) == 4
        assert all(math.isfinite(s) for s in res["scores"])


def test_footprint_accounting_matches_pusht_contract():
    a_fp32 = LeWmPushTNativeAdapter(synthetic=True, device="cpu", dtype="fp32")
    a_f16 = LeWmPushTNativeAdapter(synthetic=True, device="cpu", dtype="f16")
    a_bf16 = LeWmPushTNativeAdapter(synthetic=True, device="cpu", dtype="bf16")

    f_full = a_fp32.estimate_footprint(
        {"num_candidates": 8, "chunk_size": None, "storage_dtype": "f32"}
    )
    f_chunk = a_fp32.estimate_footprint(
        {"num_candidates": 8, "chunk_size": 3, "storage_dtype": "f32"}
    )
    f_f16 = a_f16.estimate_footprint(
        {"num_candidates": 8, "chunk_size": 3, "storage_dtype": "f16"}
    )
    f_bf16 = a_bf16.estimate_footprint(
        {"num_candidates": 8, "chunk_size": 3, "storage_dtype": "bf16"}
    )

    # Exact PushT contract: 1 [CLS] * hist=3 * D=192 + hist=3 * action_dim=2 FP32.
    expected_latent_fp32 = 1 * 3 * 192 * 4
    expected_latent_f16 = 1 * 3 * 192 * 2
    expected_action_fp32 = 3 * 2 * 4
    assert f_full["immutable_prefix_bytes"] == 0
    assert f_full["fixed_bytes"] == f_full["weights_bytes"]
    assert f_full["latent_ring_bytes"] == expected_latent_fp32
    assert f_full["action_ring_bytes"] == expected_action_fp32
    assert f_full["per_candidate_bytes"] == expected_latent_fp32 + expected_action_fp32
    assert f_full["cow_mutable_bytes"] == f_full["per_candidate_bytes"] * 8
    assert f_chunk["cow_mutable_bytes"] == f_chunk["per_candidate_bytes"] * 3

    schema_f16 = StateSchemaSpec.lewm_pusht(dtype="f16")
    assert schema_f16.component("latent_ring").bytes_per_branch == expected_latent_f16
    assert schema_f16.component("action_ring").bytes_per_branch == expected_action_fp32
    assert f_f16["latent_ring_bytes"] == expected_latent_f16
    assert f_f16["per_candidate_bytes"] == expected_latent_f16 + expected_action_fp32
    assert f_bf16["per_candidate_bytes"] == expected_latent_f16 + expected_action_fp32
    assert f_f16["fixed_bytes"] < f_full["fixed_bytes"]


def test_zero_cross_branch_ring_leakage_and_in_place_ring_roll():
    adapter = LeWmPushTNativeAdapter(synthetic=True, device="cpu", dtype="fp32")
    iso = verify_ring_isolation(adapter, seed=17)
    assert all(iso.values()), iso

    ctx = {"seed": 17, "horizon": 3, "storage_dtype": "f32"}
    parent = adapter.encode([("obs", "f32", [3, 192])], ctx)
    assert tuple(parent["latent_ring"].shape) == (3, 192) if _TORCH_AVAILABLE else len(parent["latent_ring"]) == 3
    assert tuple(parent["action_ring"].shape) == (3, 2) if _TORCH_AVAILABLE else len(parent["action_ring"]) == 3

    branches = adapter.fork_meta(parent, 4)
    assert len(branches) == 4
    assert adapter.fork_meta(parent, 0) == []

    # Every branch must own an independent deep-cloned ring buffer (zero shared storage).
    if _TORCH_AVAILABLE:
        parent_lr_snap = parent["latent_ring"].clone()
        parent_ar_snap = parent["action_ring"].clone()
        for br in branches:
            assert br["latent_ring"] is not parent["latent_ring"]
            assert br["action_ring"] is not parent["action_ring"]
            assert br["latent_ring"].data_ptr() != parent["latent_ring"].data_ptr()
            assert br["action_ring"].data_ptr() != parent["action_ring"].data_ptr()

        br0_lr_ptr = branches[0]["latent_ring"].data_ptr()
        br0_ar_ptr = branches[0]["action_ring"].data_ptr()
        prev_frame1 = branches[0]["latent_ring"][1].clone()
        prev_frame2 = branches[0]["latent_ring"][2].clone()

        stepped, metrics = adapter.step_batch(branches, ("action", "f32", [2]), ctx)
        assert metrics["step_calls"] == 4
        assert metrics["host_copy_bytes"] == 0
        assert metrics["host_sync_ops"] == 0
        assert metrics["duration_ns"] > 0

        # Buffers rolled in-place on the cloned branch buffer without touching parent.
        assert stepped[0]["latent_ring"].data_ptr() == br0_lr_ptr
        assert stepped[0]["action_ring"].data_ptr() == br0_ar_ptr
        assert torch.equal(stepped[0]["latent_ring"][0], prev_frame1)
        assert torch.equal(stepped[0]["latent_ring"][1], prev_frame2)
        assert not torch.equal(stepped[0]["latent_ring"][2], prev_frame2)
        assert torch.equal(parent["latent_ring"], parent_lr_snap)
        assert torch.equal(parent["action_ring"], parent_ar_snap)


def test_determinism_action_sensitivity_and_fp32_neg_mse_finiteness():
    adapter = LeWmPushTNativeAdapter(synthetic=True, device="cpu", dtype="fp32")

    run_a = run_direct_rollout(adapter, num_candidates=6, horizon=3, chunk_size=None, seed=99)
    run_b = run_direct_rollout(adapter, num_candidates=6, horizon=3, chunk_size=None, seed=99)
    assert run_a["scores"] == run_b["scores"]
    assert run_a["ranked_indices"] == run_b["ranked_indices"]
    assert run_a["uncertainties"] is None
    assert run_a["step_calls"] == 18
    assert run_a["host_copy_bytes"] == 0
    assert run_a["host_sync_ops"] == 0
    assert len(set(round(s, 7) for s in run_a["scores"])) > 1

    # Verify exact FP32 NegMseLastStep math against manual calculation.
    ctx = {"seed": 99, "horizon": 2}
    root = adapter.encode([("obs", "f32", [3, 192])], ctx)
    branches = adapter.fork_meta(root, 4)
    stepped, _ = adapter.step_batch(branches, ("action", "f32", [2]), ctx)

    mse_out = adapter.score_batch(stepped, "goal_0", "neg_mse_last_step")
    assert mse_out["uncertainties"] is None
    assert len(mse_out["scores"]) == 4
    if _TORCH_AVAILABLE:
        goal_fp32 = stepped[0]["goal_latent"].float()
        for i, st in enumerate(stepped):
            expected = float(-((st["latent_ring"][-1].float() - goal_fp32) ** 2).mean().item())
            assert math.isclose(mse_out["scores"][i], expected, rel_tol=1e-6, abs_tol=1e-7)

    for objective in ("neg_mse_last_step", "mean_neg_l1", "l2"):
        scored = adapter.score_batch(stepped, "goal_0", objective)
        assert all(isinstance(v, float) and math.isfinite(v) for v in scored["scores"])
        assert all(v <= 0.0 for v in scored["scores"])

    assert _rank_fp32_lowest_index([-1.0, -0.5, -0.5, -2.0]) == [1, 2, 0, 3]


@pytest.mark.parametrize("dtype", ["fp32", "f16", "bf16"])
def test_chunk_size_invariance(dtype: str):
    adapter = LeWmPushTNativeAdapter(synthetic=True, device="cpu", dtype=dtype)
    res_none = run_direct_rollout(adapter, num_candidates=8, horizon=3, chunk_size=None, seed=42)
    res_c3 = run_direct_rollout(adapter, num_candidates=8, horizon=3, chunk_size=3, seed=42)
    res_c1 = run_direct_rollout(adapter, num_candidates=8, horizon=3, chunk_size=1, seed=42)

    tol = 1e-5 if dtype == "fp32" else 5e-3
    assert max(abs(a - b) for a, b in zip(res_none["scores"], res_c3["scores"])) <= tol
    assert max(abs(a - b) for a, b in zip(res_none["scores"], res_c1["scores"])) <= tol
    assert res_none["ranked_indices"] == res_c3["ranked_indices"]
    assert res_none["ranked_indices"] == res_c1["ranked_indices"]


def test_pure_python_fallback_path(monkeypatch):
    py_pred = _PurePythonLeWmPushTPredictor(init_seed=5)
    adapter_injected = LeWmPushTNativeAdapter(predictor=py_pred, dtype="fp32")
    assert adapter_injected.capabilities()["device"] == "python"
    assert adapter_injected.capabilities()["supports_prefix_share"] is False

    monkeypatch.setattr(lewm_mod, "_TORCH_AVAILABLE", False)
    adapter_fallback = LeWmPushTNativeAdapter(synthetic=True, device="cpu", dtype="fp32")
    assert adapter_fallback.capabilities()["device"] == "python"
    assert isinstance(adapter_fallback.predictor, _PurePythonLeWmPushTPredictor)

    iso = verify_ring_isolation(adapter_fallback, seed=12)
    assert all(iso.values())
    r_none = run_direct_rollout(adapter_fallback, num_candidates=5, horizon=2, chunk_size=None, seed=12)
    r_c3 = run_direct_rollout(adapter_fallback, num_candidates=5, horizon=2, chunk_size=3, seed=12)
    assert r_none["scores"] == r_c3["scores"]
    assert r_none["ranked_indices"] == r_c3["ranked_indices"]
    assert r_none["host_copy_bytes"] == 0
    assert r_none["host_sync_ops"] == 0


def test_world_engine_native_gating_when_unbuilt(monkeypatch):
    import branchrt.api as api_mod

    adapter = LeWmPushTNativeAdapter(synthetic=True, device="cpu", dtype="fp32")
    monkeypatch.setattr(api_mod, "_NATIVE_AVAILABLE", False)
    monkeypatch.setattr(api_mod, "CallbackEngine", None)
    with pytest.raises(RuntimeError, match="not built"):
        WorldEngine(
            adapter,
            state_schema=StateSchemaSpec.lewm_pusht(dtype="f16"),
            backend="native",
        )


@native
def test_world_engine_native_backend_integration():
    adapter = LeWmPushTNativeAdapter(synthetic=True, device="cpu", dtype="fp32")
    we = WorldEngine(
        adapter,
        state_schema=StateSchemaSpec.lewm_pusht(dtype="f32"),
        memory_budget=64 << 20,
        backend="native",
    )
    caps = we.capabilities()
    assert caps["mode"] == "native_callback"
    assert caps["supports_native_callback_rollout"] is True
    assert caps["supports_prefix_share_metadata"] is False
    assert caps["schema_name"] == "lewm-pusht"

    root = we.encode([("obs", "f32", [3, 192])])
    branches = we.fork(root, count=8)
    out_full = we.rollout(branches, [[0.0] * 2] * 8, horizon=3, chunk_size=None, seed=42)
    out_chunked = we.rollout(branches, [[0.0] * 2] * 8, horizon=3, chunk_size=3, seed=42)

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

    mse_res = we.execute_rollout(
        num_candidates=8,
        horizon=3,
        chunk_size=None,
        seed=42,
        storage_dtype="f32",
        obs=[("obs", "f32", [3, 192])],
        objective="neg_mse_last_step",
    )
    assert mse_res.status == "completed"
    assert mse_res.zero_leak is True
    assert len(mse_res.scores) == 8
    assert all(math.isfinite(float(s)) for s in mse_res.scores)

    ranked_full = we.rank(out_full, objective="neg_mse_last_step", top_k=3)
    ranked_chunked = we.rank(out_chunked, objective="neg_mse_last_step", top_k=3)
    assert [r["candidate_idx"] for r in ranked_full["ranked"]] == [
        r["candidate_idx"] for r in ranked_chunked["ranked"]
    ]


def test_cli_self_test_and_checkpoint_guards(tmp_path: Path, capsys):
    out_self = tmp_path / "lewm_self_test.json"
    rc = adapter_cli_main(["--self-test", "--device", "cpu", "--out", str(out_self)])
    assert rc == 0
    report = json.loads(out_self.read_text(encoding="utf-8"))
    assert report["status"] == "ok"
    assert report["model_id"] == "lewm-pusht-synthetic"
    assert report["capabilities"]["mode"] == "synthetic_test"
    assert report["capabilities"]["real_checkpoint_loaded"] is False
    assert report["capabilities"]["supports_prefix_share"] is False
    assert report["capabilities"]["history_size"] == 3
    assert report["capabilities"]["embed_dim"] == 192
    assert report["capabilities"]["action_dim"] == 2
    assert all(report["ring_isolation"].values())
    assert report["direct_protocol"]["top1_match"] is True
    assert report["direct_protocol"]["host_copy_bytes"] == 0
    assert report["direct_protocol"]["host_sync_ops"] == 0

    out_skip = tmp_path / "missing_ckpt.json"
    rc2 = adapter_cli_main(
        ["--checkpoint-dir", str(tmp_path / "nonexistent"), "--out", str(out_skip)]
    )
    assert rc2 == 0
    skip_report = json.loads(out_skip.read_text(encoding="utf-8"))
    assert skip_report["status"] == "skipped_missing_checkpoint"

    droid_dir = tmp_path / "droid_ckpt"
    _write_config(droid_dir, action_input_dim=DROID_ACTION_INPUT_DIM, include_weights=True)
    with pytest.raises(ConfigMismatch, match="DROID config"):
        adapter_cli_main(["--checkpoint-dir", str(droid_dir)])
    _ = capsys.readouterr()
