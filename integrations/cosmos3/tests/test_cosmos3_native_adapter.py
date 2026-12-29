"""Contract, 6-role isolation, chunk-invariance, and native WorldEngine tests for Cosmos3EdgeNativeAdapter."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_BRANCHRT_PY = _REPO_ROOT / "crates" / "branchrt-py" / "python"
_COSMOS3_DIR = Path(__file__).resolve().parents[1]

for _p in (_BRANCHRT_PY, _COSMOS3_DIR):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import branchrt  # noqa: E402
import cosmos3_native_adapter as c3_mod  # noqa: E402
from branchrt import StateSchemaSpec, WorldEngine  # noqa: E402
from cosmos3_native_adapter import (  # noqa: E402
    _TORCH_AVAILABLE,
    STATE_ROLES,
    Cosmos3EdgeNativeAdapter,
    _PurePythonCosmos3Simulator,
    _rank_fp32_lowest_index,
    compute_und_kv_fingerprint,
    main as adapter_cli_main,
    run_direct_rollout,
    verify_6role_isolation,
)

if _TORCH_AVAILABLE:
    import torch


native = pytest.mark.skipif(
    not branchrt._NATIVE_AVAILABLE,
    reason="branchrt._native not built in this environment",
)


def test_protocol_completeness_and_fail_closed_guards(tmp_path: Path, monkeypatch):
    adapter = Cosmos3EdgeNativeAdapter(synthetic=True, device="cpu", dtype="bf16")
    assert adapter.model_id == "cosmos3-edge-synthetic"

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
    assert caps["action_dim"] == 64
    assert caps["host_sync_ops_per_step"] == 0
    assert caps["supports_prefix_share"] is True
    assert caps["supports_uncertainty"] is False
    assert caps["state_roles"] == list(STATE_ROLES)
    assert caps["mode"] == "synthetic_test"
    assert caps["real_checkpoint_loaded"] is False
    assert caps["device"] == "cpu"
    assert caps["dtype"] == "bf16"

    # Fail-closed construction guards
    with pytest.raises(ValueError, match="silent fallback"):
        Cosmos3EdgeNativeAdapter()
    with pytest.raises(ValueError, match="both"):
        Cosmos3EdgeNativeAdapter(checkpoint_dir=tmp_path, synthetic=True)
    with pytest.raises(FileNotFoundError):
        Cosmos3EdgeNativeAdapter(checkpoint_dir=tmp_path / "missing_dir", device="cpu")

    # Missing diffusers 0.44.0 overlay fails closed even when transformer/config.json exists
    fake_ckpt = tmp_path / "cosmos3_edge"
    (fake_ckpt / "transformer").mkdir(parents=True)
    (fake_ckpt / "transformer" / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(c3_mod, "has_diffusers", lambda: False)
    monkeypatch.setattr(c3_mod, "package_version", lambda _name: None)
    with pytest.raises(RuntimeError, match="diffusers 0.44.0 overlay"):
        Cosmos3EdgeNativeAdapter(checkpoint_dir=fake_ckpt, device="cpu")

    # Linux CUDA MemAvailable < 25.0 GiB guard fails closed
    if _TORCH_AVAILABLE:
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(c3_mod, "get_mem_available_gib", lambda: 12.5)
        with pytest.raises(MemoryError, match="MemAvailable"):
            Cosmos3EdgeNativeAdapter._resolve_torch_device("cuda", 25.0)


def test_estimate_footprint_reflects_all_6_roles():
    a_bf16 = Cosmos3EdgeNativeAdapter(synthetic=True, device="cpu", dtype="bf16")
    a_fp32 = Cosmos3EdgeNativeAdapter(synthetic=True, device="cpu", dtype="fp32")

    f_full = a_bf16.estimate_footprint({"num_candidates": 8, "chunk_size": None, "storage_dtype": "bf16"})
    f_chunk = a_bf16.estimate_footprint({"num_candidates": 8, "chunk_size": 3, "storage_dtype": "bf16"})
    f_fp32 = a_fp32.estimate_footprint({"num_candidates": 8, "chunk_size": 3, "storage_dtype": "fp32"})

    for key in (
        "weights_bytes",
        "immutable_prefix_bytes",
        "cow_mutable_bytes",
        "fixed_bytes",
        "per_candidate_bytes",
    ):
        assert f_full[key] > 0

    assert set(f_full["role_breakdown"].keys()) == set(STATE_ROLES)
    assert f_full["immutable_prefix_bytes"] == f_full["role_breakdown"]["und_text_kv"]
    assert f_full["fixed_bytes"] == f_full["weights_bytes"] + f_full["immutable_prefix_bytes"]
    assert f_full["cow_mutable_bytes"] == f_full["per_candidate_bytes"] * 8
    assert f_chunk["cow_mutable_bytes"] == f_chunk["per_candidate_bytes"] * 3
    assert f_fp32["fixed_bytes"] > f_full["fixed_bytes"]


def test_6_roles_present_und_kv_immutable_and_zero_cross_branch_leakage():
    adapter = Cosmos3EdgeNativeAdapter(synthetic=True, device="cpu", dtype="bf16")
    ctx = {"seed": 17, "horizon": 2, "storage_dtype": "bf16"}
    root = adapter.encode([("obs", "bf16", [6, 64])], ctx)

    assert all(role in root for role in STATE_ROLES)
    assert root["scheduler_step"] == 0
    assert root["frozen"] is True
    assert root["vae_conv_state"][0] is None
    assert root["vae_conv_state"][1] == "Rep"
    assert isinstance(root["vae_conv_state"][1], str)
    assert root["vae_conv_state"][3] == "Rep"
    assert root["vae_conv_state"][4] is None

    fp_before = compute_und_kv_fingerprint(root["und_text_kv"])
    assert fp_before == root["und_text_kv_fingerprint"]

    branches = adapter.fork_meta(root, 4)
    assert len(branches) == 4
    for idx, br in enumerate(branches):
        assert all(role in br for role in STATE_ROLES)
        assert br["candidate_index"] == idx
        assert br["scheduler_step"] == 0
        assert br["frozen"] is False
        assert br["und_text_kv"] is root["und_text_kv"]
        assert br["vae_conv_state"][0] is None
        assert br["vae_conv_state"][1] == "Rep"
        assert br["vae_conv_state"][3] == "Rep"
        assert br["vae_conv_state"][4] is None

    # Mutate branch 0 across mutable roles; parent and siblings must be untouched.
    if _TORCH_AVAILABLE:
        b1_vis_snap = branches[1]["active_noisy_chunk"]["vision_latents"].clone()
        b1_act_snap = branches[1]["active_noisy_chunk"]["action_latents"].clone()
        b1_vae_snap = branches[1]["vae_conv_state"][2].clone()
        b1_rng_snap = branches[1]["rng_state"].clone()
        b1_clean_snap = branches[1]["gen_clean_kv"][0][0].clone()

        branches[0]["active_noisy_chunk"]["vision_latents"].fill_(1234.0)
        branches[0]["active_noisy_chunk"]["action_latents"].fill_(-99.0)
        branches[0]["vae_conv_state"][2].fill_(555.0)
        branches[0]["rng_state"].fill_(0)
        branches[0]["gen_clean_kv"][0][0].fill_(42.0)

        assert torch.equal(branches[1]["active_noisy_chunk"]["vision_latents"], b1_vis_snap)
        assert torch.equal(branches[1]["active_noisy_chunk"]["action_latents"], b1_act_snap)
        assert torch.equal(branches[1]["vae_conv_state"][2], b1_vae_snap)
        assert torch.equal(branches[1]["rng_state"], b1_rng_snap)
        assert torch.equal(branches[1]["gen_clean_kv"][0][0], b1_clean_snap)

    # Step clean branches [1, 2, 3] and verify und_text_kv + sentinels remain intact.
    stepped, metrics = adapter.step_batch(branches[1:], ("action", "f32", [64]), ctx)
    assert metrics["step_calls"] == 3
    assert metrics["host_copy_bytes"] == 0
    assert metrics["host_sync_ops"] == 0
    assert metrics["duration_ns"] > 0

    assert root["scheduler_step"] == 0
    assert compute_und_kv_fingerprint(root["und_text_kv"]) == fp_before
    for st in stepped:
        assert st["scheduler_step"] == 1
        assert st["und_text_kv"] is root["und_text_kv"]
        assert compute_und_kv_fingerprint(st["und_text_kv"]) == fp_before
        assert st["vae_conv_state"][0] is None
        assert st["vae_conv_state"][1] == "Rep"
        assert isinstance(st["vae_conv_state"][1], str)
        assert st["vae_conv_state"][3] == "Rep"
        assert st["vae_conv_state"][4] is None

    iso = verify_6role_isolation(adapter, seed=17)
    assert all(iso.values())


def test_determinism_action_sensitivity_and_fp32_score_finiteness():
    adapter = Cosmos3EdgeNativeAdapter(synthetic=True, device="cpu", dtype="fp32")
    run_a = run_direct_rollout(adapter, num_candidates=5, horizon=2, chunk_size=None, seed=99)
    run_b = run_direct_rollout(adapter, num_candidates=5, horizon=2, chunk_size=None, seed=99)

    assert run_a["scores"] == run_b["scores"]
    assert run_a["ranked_indices"] == run_b["ranked_indices"]
    assert run_a["uncertainties"] is None
    assert run_a["step_calls"] == 10
    assert run_a["host_copy_bytes"] == 0
    assert run_a["host_sync_ops"] == 0
    assert len(set(round(s, 7) for s in run_a["scores"])) > 1

    ctx = {"seed": 99, "horizon": 2}
    root = adapter.encode([("obs", "f32", [6, 64])], ctx)
    branches = adapter.fork_meta(root, 4)
    stepped, _ = adapter.step_batch(branches, ("action", "f32", [64]), ctx)

    for objective in ("mean_neg_l1", "l2", "neg_mse_last_step"):
        scored = adapter.score_batch(stepped, "goal_0", objective)
        assert scored["uncertainties"] is None
        assert len(scored["scores"]) == 4
        assert all(isinstance(v, float) and math.isfinite(v) for v in scored["scores"])
        assert all(v <= 0.0 for v in scored["scores"])

    assert _rank_fp32_lowest_index([-1.0, -0.5, -0.5, -2.0]) == [1, 2, 0, 3]


@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_chunk_size_invariance(dtype: str):
    adapter = Cosmos3EdgeNativeAdapter(synthetic=True, device="cpu", dtype=dtype)
    res_none = run_direct_rollout(adapter, num_candidates=8, horizon=2, chunk_size=None, seed=42)
    res_c3 = run_direct_rollout(adapter, num_candidates=8, horizon=2, chunk_size=3, seed=42)
    res_c1 = run_direct_rollout(adapter, num_candidates=8, horizon=2, chunk_size=1, seed=42)

    tol = 1e-5 if dtype == "fp32" else 5e-3
    assert max(abs(a - b) for a, b in zip(res_none["scores"], res_c3["scores"])) <= tol
    assert max(abs(a - b) for a, b in zip(res_none["scores"], res_c1["scores"])) <= tol
    assert res_none["ranked_indices"] == res_c3["ranked_indices"]
    assert res_none["ranked_indices"] == res_c1["ranked_indices"]


def test_pure_python_fallback_path(monkeypatch):
    monkeypatch.setattr(c3_mod, "_TORCH_AVAILABLE", False)
    adapter = Cosmos3EdgeNativeAdapter(synthetic=True, device="cpu", dtype="fp32")
    assert adapter.capabilities()["device"] == "python"
    assert isinstance(adapter.model, _PurePythonCosmos3Simulator)

    iso = verify_6role_isolation(adapter, seed=12)
    assert all(iso.values())
    r_none = run_direct_rollout(adapter, num_candidates=5, horizon=2, chunk_size=None, seed=12)
    r_c3 = run_direct_rollout(adapter, num_candidates=5, horizon=2, chunk_size=3, seed=12)
    assert r_none["scores"] == r_c3["scores"]
    assert r_none["ranked_indices"] == r_c3["ranked_indices"]


def test_world_engine_native_gating_when_unbuilt(monkeypatch):
    import branchrt.api as api_mod

    adapter = Cosmos3EdgeNativeAdapter(synthetic=True, device="cpu", dtype="bf16")
    monkeypatch.setattr(api_mod, "_NATIVE_AVAILABLE", False)
    monkeypatch.setattr(api_mod, "CallbackEngine", None)
    with pytest.raises(RuntimeError, match="not built"):
        WorldEngine(
            adapter,
            state_schema=StateSchemaSpec.cosmos3_nano(dtype="bf16"),
            backend="native",
        )


@native
def test_world_engine_native_backend_integration():
    adapter = Cosmos3EdgeNativeAdapter(synthetic=True, device="cpu", dtype="bf16")
    we = WorldEngine(
        adapter,
        state_schema=StateSchemaSpec.cosmos3_nano(dtype="bf16"),
        backend="native",
    )
    caps = we.capabilities()
    assert caps["mode"] == "native_callback"
    assert caps["supports_native_callback_rollout"] is True
    assert caps["schema_name"] == "cosmos3-nano"

    root = we.encode([("obs", "bf16", [6, 64])])
    branches = we.fork(root, count=6)
    out_full = we.rollout(
        branches, [[0.0] * 64] * 6, horizon=2, chunk_size=None, seed=42, storage_dtype="bf16"
    )
    out_chunked = we.rollout(
        branches, [[0.0] * 64] * 6, horizon=2, chunk_size=3, seed=42, storage_dtype="bf16"
    )

    assert out_full["status"] == "completed"
    assert out_full["zero_leak"] is True
    assert out_chunked["zero_leak"] is True
    assert out_full["host_copy_bytes"] == 0
    assert out_full["host_sync_ops"] == 0
    assert out_full["step_calls"] == 12
    assert out_chunked["step_calls"] == 12

    scores_full = [f["score_fp32"] for f in out_full["futures"]]
    scores_chunked = [f["score_fp32"] for f in out_chunked["futures"]]
    assert max(abs(a - b) for a, b in zip(scores_full, scores_chunked)) <= 5e-3


def test_cli_self_test_and_missing_checkpoint_dir(tmp_path: Path, capsys):
    out_self = tmp_path / "cosmos3_self_test.json"
    rc = adapter_cli_main(["--self-test", "--device", "cpu", "--out", str(out_self)])
    assert rc == 0
    report = json.loads(out_self.read_text(encoding="utf-8"))
    assert report["status"] == "ok"
    assert report["capabilities"]["mode"] == "synthetic_test"
    assert report["capabilities"]["real_checkpoint_loaded"] is False
    assert report["isolation"]["und_text_kv_fingerprint_unchanged"] is True
    assert report["isolation"]["active_noisy_chunk_zero_leakage"] is True
    assert report["isolation"]["vae_conv_state_zero_leakage"] is True
    assert report["isolation"]["vae_rep_vs_none_sentinels_preserved"] is True
    assert report["direct_protocol"]["top1_match"] is True
    assert report["direct_protocol"]["host_copy_bytes"] == 0
    assert report["direct_protocol"]["host_sync_ops"] == 0

    out_err = tmp_path / "missing_ckpt.json"
    rc2 = adapter_cli_main(
        ["--checkpoint-dir", str(tmp_path / "nonexistent"), "--out", str(out_err)]
    )
    assert rc2 == 1
    err_report = json.loads(out_err.read_text(encoding="utf-8"))
    assert err_report["status"] == "error"
    assert err_report["error_type"] == "FileNotFoundError"
    _ = capsys.readouterr()
