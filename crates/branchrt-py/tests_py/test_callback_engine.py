"""pytest suite for `CallbackEngine` and `WorldEngine(..., backend="native")`.

Pure-Python gating tests always run; `@native` tests exercise the compiled
`branchrt._native` extension when available and skip cleanly otherwise.
"""

from __future__ import annotations

import threading
import pytest

import branchrt
from branchrt import StateSchemaSpec, WorldEngine

native = pytest.mark.skipif(
    not branchrt._NATIVE_AVAILABLE, reason="branchrt._native not built"
)


class DeterministicCallbackAdapter:
    """Minimal deterministic Python world-model adapter for contract tests."""

    def __init__(
        self,
        *,
        action_dim: int = 2,
        host_sync_ops_per_step: int = 0,
        report_host_copy_bytes: int = 0,
        report_host_sync_ops: int = 0,
        score_format: str = "dict",
        step_hook=None,
    ) -> None:
        self.model_id = "det-callback-v1"
        self.action_dim = action_dim
        self.host_sync_ops_per_step = host_sync_ops_per_step
        self.report_host_copy_bytes = report_host_copy_bytes
        self.report_host_sync_ops = report_host_sync_ops
        self.score_format = score_format
        self.step_hook = step_hook

    def capabilities(self) -> dict:
        return {
            "action_dim": self.action_dim,
            "host_sync_ops_per_step": self.host_sync_ops_per_step,
            "supports_prefix_share": True,
            "supports_uncertainty": True,
        }

    def estimate_footprint(self, shape: dict) -> dict:
        per_cand = 4096
        chunk = shape["chunk_size"] or shape["num_candidates"]
        return {
            "weights_bytes": 1024,
            "immutable_prefix_bytes": 0,
            "cow_mutable_bytes": per_cand * chunk,
            "transient_workspace_bytes": 0,
            "host_pinned_staging_bytes": 0,
            "fixed_bytes": 1024,
            "per_candidate_bytes": per_cand,
            "includes_transient_spike": False,
        }

    def encode(self, obs_list, ctx):
        return {"obs": list(obs_list), "seed": ctx["seed"], "step": 0}

    def fork_meta(self, parent, n_branches: int):
        return [
            {
                "candidate_idx": i,
                "seed": parent["seed"],
                "step": parent["step"],
                "score_acc": -float(i // 2),
            }
            for i in range(n_branches)
        ]

    def step_batch(self, states, action_spec, ctx):
        if self.step_hook is not None:
            self.step_hook(states, action_spec, ctx)
        next_states = [
            {
                "candidate_idx": s["candidate_idx"],
                "seed": s["seed"],
                "step": s["step"] + 1,
                "score_acc": s["score_acc"] - 0.5,
            }
            for s in states
        ]
        metrics = {
            "step_calls": len(states),
            "host_copy_bytes": self.report_host_copy_bytes,
            "host_sync_ops": self.report_host_sync_ops,
            "duration_ns": len(states) * 10,
        }
        return next_states, metrics

    def score_batch(self, states, goal_id: str, objective: str):
        scores = [float(s["score_acc"]) for s in states]
        uncs = [0.1 * float(s["step"]) for s in states]
        if self.score_format == "list":
            return scores
        if self.score_format == "tuple":
            return scores, uncs
        if self.score_format == "tuple_none":
            return scores, None
        return {"scores": scores, "uncertainties": uncs}


def make_request(n: int = 8, h: int = 3, **kw) -> dict:
    req = {
        "num_candidates": n,
        "horizon": h,
        "action_repeat": 1,
        "seed": 42,
        "storage_dtype": "f32",
        "obs": [("obs", "f16", [16])],
    }
    req.update(kw)
    return req


# --- pure-Python tests (run even without _native) ---------------------------


def test_callback_engine_symbol_and_world_engine_gating_pure_python(monkeypatch):
    assert "CallbackEngine" in branchrt.__all__
    if branchrt._NATIVE_AVAILABLE:
        assert branchrt.CallbackEngine is not None
    else:
        assert branchrt.CallbackEngine is None

    # backend='cuda' always fails closed.
    with pytest.raises(NotImplementedError, match="backend='cuda'"):
        WorldEngine(DeterministicCallbackAdapter(), backend="cuda")

    # Incomplete model without the 4 callback methods fails honestly.
    with pytest.raises((RuntimeError, NotImplementedError)):
        WorldEngine(object(), backend="native")

    # When _native is unavailable, backend='native' raises RuntimeError even for
    # a valid callback adapter (never silently falls back).
    import branchrt.api as api_mod

    monkeypatch.setattr(api_mod, "_NATIVE_AVAILABLE", False)
    monkeypatch.setattr(api_mod, "CallbackEngine", None)
    with pytest.raises(RuntimeError, match="not built"):
        WorldEngine(DeterministicCallbackAdapter(), backend="native")

    # Mock mode does not expose execute_rollout.
    mock_eng = WorldEngine(None, backend="mock")
    with pytest.raises(NotImplementedError, match="execute_rollout"):
        mock_eng.execute_rollout(num_candidates=2, horizon=1)


# --- native extension tests -------------------------------------------------


@native
def test_callback_engine_and_world_engine_full_lifecycle():
    adapter = DeterministicCallbackAdapter()
    eng = branchrt.CallbackEngine(adapter, budget_bytes=16 << 20, safety_margin_bytes=1 << 20)
    assert eng.model_handle().model_id == "det-callback-v1"

    root = eng.create_state([("obs", "f16", [16])])
    kids = eng.fork_state(root, 4)
    assert len(kids) == 4
    eng.release_state(kids[0])
    with pytest.raises(branchrt.BranchError) as ei:
        eng.release_state(kids[0])
    assert ei.value.code == "handle_expired"

    res = eng.execute(make_request(n=6, h=2))
    assert res.status == "completed"
    assert res.completed_candidates == 6
    assert res.step_calls == 12
    assert res.host_copy_bytes == 0
    assert res.host_sync_ops == 0
    assert res.zero_leak is True
    # candidate_idx 0,1 -> -0 - 1.0 = -1.0; 2,3 -> -2.0; 4,5 -> -3.0
    assert res.scores == [-1.0, -1.0, -2.0, -2.0, -3.0, -3.0]
    assert res.uncertainties == [pytest.approx(0.2)] * 6

    # WorldEngine(..., backend="native") lifecycle & honest capabilities.
    we = WorldEngine(
        DeterministicCallbackAdapter(),
        state_schema=StateSchemaSpec.robojepa_22m(),
        memory_budget=16 << 20,
        backend="native",
    )
    caps = we.capabilities()
    assert caps["mode"] == "native_callback"
    assert caps["native_extension_available"] is True
    assert caps["cuda_world_engine_implemented"] is False
    assert caps["supports_real_gpu_rollout"] is False
    assert caps["supports_native_callback_rollout"] is True

    w_root = we.encode([("obs", "f16", [16])])
    assert w_root.mode == "native_callback"
    assert w_root.frozen is True
    w_branches = we.fork(w_root, count=4)
    assert len(w_branches) == 4
    assert all(b.parent_id == w_root.state_id for b in w_branches)

    out = we.rollout(w_branches, [[0.0]] * 4, horizon=2)
    assert out["mode"] == "native_callback"
    assert out["real_gpu_executed"] is False
    assert out["zero_leak"] is True
    assert out["status"] == "completed"

    ranked = we.rank(out, top_k=3)
    assert ranked["mode"] == "native_callback"
    assert ranked["tie_break"] == "lowest_index"
    # Candidates 0 and 1 tie at -1.0; lowest-index breaks ties -> [0, 1, 2].
    assert [r["candidate_idx"] for r in ranked["ranked"]] == [0, 1, 2]


@native
@pytest.mark.parametrize("score_format", ["list", "tuple", "tuple_none", "dict"])
def test_callback_engine_score_formats_and_chunk_invariance(score_format):
    adapter = DeterministicCallbackAdapter(score_format=score_format)
    eng = branchrt.CallbackEngine(adapter, budget_bytes=16 << 20)
    res_full = eng.execute(make_request(n=8, h=3))
    res_chunked = eng.execute(make_request(n=8, h=3, chunk_size=3))
    assert res_full.scores == res_chunked.scores
    assert res_full.zero_leak is True
    assert res_chunked.zero_leak is True


@native
def test_callback_engine_device_only_rejects_host_ops():
    # Host copy bytes > 0 during step_batch rejected under DeviceOnly.
    copy_adapter = DeterministicCallbackAdapter(report_host_copy_bytes=64)
    eng = branchrt.CallbackEngine(copy_adapter, budget_bytes=16 << 20)
    with pytest.raises(branchrt.BranchError) as ei:
        eng.execute(make_request(n=4, h=1))
    assert ei.value.code == "unexpected_host_copy"

    # Host sync ops > 0 during step_batch rejected under DeviceOnly.
    sync_metric_adapter = DeterministicCallbackAdapter(report_host_sync_ops=1)
    eng2 = branchrt.CallbackEngine(sync_metric_adapter, budget_bytes=16 << 20)
    with pytest.raises(branchrt.BranchError) as ei2:
        eng2.execute(make_request(n=4, h=1))
    assert ei2.value.code == "unexpected_host_copy"

    # Capabilities declaring host_sync_ops_per_step > 0 rejected pre-flight.
    sync_cap_adapter = DeterministicCallbackAdapter(host_sync_ops_per_step=1)
    eng3 = branchrt.CallbackEngine(sync_cap_adapter, budget_bytes=16 << 20)
    with pytest.raises(branchrt.BranchError) as ei3:
        eng3.execute(make_request(n=4, h=1))
    assert ei3.value.code == "unexpected_host_copy"


@native
def test_callback_engine_budget_rejection_fail_closed():
    adapter = DeterministicCallbackAdapter()
    # fixed_bytes=1024 + per_candidate=4096 => 5120 needed for 1 candidate.
    eng = branchrt.CallbackEngine(adapter, budget_bytes=2048)
    with pytest.raises(branchrt.BranchError) as ei:
        eng.execute(make_request(n=4, h=2))
    assert ei.value.code == "insufficient_memory_budget"
    assert ei.value.retryable is True


@native
def test_callback_engine_propagates_python_exception_as_branch_error():
    class RaisingAdapter(DeterministicCallbackAdapter):
        def step_batch(self, states, action_spec, ctx):
            raise RuntimeError("boom inside step_batch")

    eng = branchrt.CallbackEngine(RaisingAdapter(), budget_bytes=16 << 20)
    with pytest.raises(branchrt.BranchError) as ei:
        eng.execute(make_request(n=4, h=1))
    assert ei.value.code == "invalid_config"
    assert "boom inside step_batch" in str(ei.value)


@native
def test_callback_engine_rejects_wrong_return_lengths():
    class BadForkAdapter(DeterministicCallbackAdapter):
        def fork_meta(self, parent, n_branches: int):
            return [parent] * max(0, n_branches - 1)

    eng1 = branchrt.CallbackEngine(BadForkAdapter(), budget_bytes=16 << 20)
    with pytest.raises(branchrt.BranchError) as ei1:
        eng1.execute(make_request(n=4, h=1))
    assert ei1.value.code == "invalid_config"

    class BadStepAdapter(DeterministicCallbackAdapter):
        def step_batch(self, states, action_spec, ctx):
            return states[:-1], None

    eng2 = branchrt.CallbackEngine(BadStepAdapter(), budget_bytes=16 << 20)
    with pytest.raises(branchrt.BranchError) as ei2:
        eng2.execute(make_request(n=4, h=1))
    assert ei2.value.code == "invalid_config"

    class BadScoreAdapter(DeterministicCallbackAdapter):
        def score_batch(self, states, goal_id: str, objective: str):
            return [0.0] * max(0, len(states) - 1)

    eng3 = branchrt.CallbackEngine(BadScoreAdapter(), budget_bytes=16 << 20)
    with pytest.raises(branchrt.BranchError) as ei3:
        eng3.execute(make_request(n=4, h=1))
    assert ei3.value.code == "invalid_config"


@native
def test_callback_engine_pre_cancelled_and_cross_thread_cancel():
    # Pre-cancelled token.
    eng = branchrt.CallbackEngine(DeterministicCallbackAdapter(), budget_bytes=16 << 20)
    tok = eng.new_token()
    tok.cancel("graceful_chunk")
    res = eng.execute(make_request(n=6, h=2, chunk_size=2), token=tok)
    assert res.status == "cancelled"
    assert res.completed_candidates == 0
    assert res.zero_leak is True

    # Cross-thread cancel while execute is running (verifies D4 / non-blocking cancel).
    in_chunk = threading.Event()
    proceed = threading.Event()
    cancel_results: list[bool] = []

    def hook(states, action_spec, ctx):
        if not in_chunk.is_set():
            in_chunk.set()
            proceed.wait(timeout=5.0)

    def canceller():
        assert in_chunk.wait(timeout=5.0)
        cancel_results.append(eng2.cancel(target_exec_id, "graceful_chunk"))
        proceed.set()

    eng2 = branchrt.CallbackEngine(
        DeterministicCallbackAdapter(step_hook=hook), budget_bytes=16 << 20
    )
    target_exec_id = eng2.next_exec_id()
    t = threading.Thread(target=canceller, daemon=True)
    t.start()
    res2 = eng2.execute(make_request(n=6, h=1, chunk_size=2))
    t.join(timeout=5.0)

    assert cancel_results == [True]
    assert res2.status == "cancelled"
    assert res2.completed_candidates == 2
    assert res2.zero_leak is True
    assert eng2.cancel(target_exec_id, "graceful_chunk") is False
