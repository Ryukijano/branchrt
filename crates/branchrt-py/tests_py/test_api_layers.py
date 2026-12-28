"""Tests for the 3-layer public Python API (`branchrt.api`).

Runs purely in Python without requiring CUDA or `branchrt._native`.
"""

from __future__ import annotations

import pytest

import branchrt
from branchrt import (
    ComponentSchema,
    OptimizationLayer,
    OptimizationPlan,
    OptimizedModel,
    StateSchemaSpec,
    WorldEngine,
    optimize,
)


def test_layer1_optimize_works_independently_of_branching():
    def toy_model(x: float) -> float:
        return x * 2.0 + 1.0

    wrapped = optimize(
        toy_model,
        hardware="auto",
        precision="bf16",
        compile=True,
        memory_budget=1 << 30,
        fidelity="validate",
        layer="model_acceleration",
    )
    assert isinstance(wrapped, OptimizedModel)
    assert isinstance(wrapped.plan, OptimizationPlan)
    assert wrapped(3.0) == 7.0

    # Honest capability reporting: no fake speedup or phantom native passes.
    assert wrapped.plan.layer == OptimizationLayer.MODEL_ACCELERATION
    assert wrapped.plan.requires_branching is False
    assert wrapped.plan.applied_passes == ()
    assert wrapped.plan.measured_speedup is None
    assert wrapped.plan.pass_through_eager is True

    caps = wrapped.capabilities()
    assert caps["requires_branching"] is False
    assert caps["real_cuda_kernels_executed"] is False
    assert caps["measured_speedup"] is None
    assert caps["pass_through_eager"] is True


def test_optimize_validates_inputs_fail_closed():
    fn = lambda x: x  # noqa: E731
    with pytest.raises(ValueError, match="invalid layer"):
        optimize(fn, layer="magic_layer")
    with pytest.raises(ValueError, match="invalid fidelity"):
        optimize(fn, fidelity="best_effort")
    with pytest.raises(ValueError, match="invalid precision"):
        optimize(fn, precision="int3")
    with pytest.raises(ValueError, match="memory_budget"):
        optimize(fn, memory_budget=0)
    with pytest.raises(ValueError, match="memory_budget"):
        optimize(fn, memory_budget=True)


def test_schema_specs_robojepa_lewm_vjepa2_ac_and_cosmos3():
    rj = StateSchemaSpec.robojepa_22m(dtype="f16")
    rj_kv = rj.component("kv_cache")
    assert rj_kv.tokens_per_unit == 602
    assert rj_kv.padded_tokens_per_unit == 608
    assert rj_kv.exact_page_aligned is False

    # V-JEPA 2-AC critical correction: [a, s, (e), x] -> 258 / 259, NOT 256.
    v_no = StateSchemaSpec.vjepa2_ac(has_extrinsics=False, dtype="bf16")
    v_ext = StateSchemaSpec.vjepa2_ac(has_extrinsics=True, dtype="bf16")
    assert v_no.component("kv_cache").tokens_per_unit == 258
    assert v_ext.component("kv_cache").tokens_per_unit == 259
    assert v_no.component("kv_cache").padded_tokens_per_unit == 272
    assert v_ext.component("kv_cache").padded_tokens_per_unit == 272
    assert v_no.component("kv_cache").exact_page_aligned is False
    assert v_ext.component("kv_cache").exact_page_aligned is False

    # Falsely asserting exact 16-token page alignment for 258/259 must fail closed.
    for tok in (258, 259):
        bad = ComponentSchema(
            name="kv_cache",
            kind="kv_cache",
            dtype="bf16",
            prefix_invariance="block_causal_committed",
            fork_semantics="share_plus_append_paged",
            bytes_per_branch=4096,
            tokens_per_unit=tok,
            page_tokens=16,
            padded_tokens_per_unit=272,
            alignment=128,
            exact_page_aligned=True,
        )
        with pytest.raises(ValueError, match="exact_page_aligned"):
            bad.validate()

    # LeWorldModel PushT: 1 [CLS] token/frame, hist=3, Layer 1 standalone.
    lewm = StateSchemaSpec.lewm_pusht(dtype="f16")
    assert lewm.layer == OptimizationLayer.MODEL_ACCELERATION
    assert lewm.has_shareable_prefix() is False
    assert lewm.component("latent_ring").tokens_per_unit == 1
    assert lewm.component("latent_ring").bytes_per_branch == 3 * 192 * 2

    # Cosmos3-Nano 6-component snapshot metadata.
    c3 = StateSchemaSpec.cosmos3_nano(dtype="bf16")
    summary = c3.summary()
    names = [c["name"] for c in summary["components"]]
    assert names == [
        "und_text_kv",
        "gen_clean_kv",
        "active_noisy_chunk",
        "rng_state",
        "scheduler_step",
        "vae_conv_state",
    ]
    assert c3.component("und_text_kv").read_only_after_init is True
    assert c3.component("active_noisy_chunk").prefix_invariance == "non_shareable"

    # ActiveNoisyChunk marked shareable mid-chunk must fail closed.
    bad_noisy = ComponentSchema(
        name="active_noisy_chunk",
        kind="active_noisy_chunk",
        dtype="bf16",
        prefix_invariance="block_causal_committed",
        fork_semantics="share_plus_append_paged",
        bytes_per_branch=4096,
        tokens_per_unit=256,
        page_tokens=16,
        alignment=128,
    )
    with pytest.raises(ValueError, match="active_noisy_chunk"):
        bad_noisy.validate()


def test_world_engine_honest_backend_availability_and_no_silent_cuda_fallback():
    model = object()
    schema = StateSchemaSpec.cosmos3_nano()

    # Explicit CUDA request must fail closed, never silently falling back.
    with pytest.raises(NotImplementedError, match="backend='cuda'"):
        WorldEngine(model, state_schema=schema, backend="cuda")

    # Explicit native request fails honestly whether _native is built or not.
    with pytest.raises((RuntimeError, NotImplementedError)):
        WorldEngine(model, state_schema=schema, backend="native")

    # Default auto resolves to metadata-only 'schema' mode.
    eng = WorldEngine(model, state_schema=schema, memory_budget=8 << 30, backend="auto")
    caps = eng.capabilities()
    assert caps["mode"] == "schema"
    assert caps["cuda_world_engine_implemented"] is False
    assert caps["supports_real_gpu_rollout"] is False
    assert caps["supports_mock_rollout"] is False
    assert caps["supports_prefix_share_metadata"] is True
    assert caps["schema_name"] == "cosmos3-nano"

    root = eng.encode({"prompt": "robot opens drawer"})
    assert root.frozen is True
    assert root.mode == "schema"
    branches = eng.fork(root, count=3)
    assert len(branches) == 3
    assert all(b.parent_id == root.state_id and b.mode == "schema" for b in branches)

    with pytest.raises(NotImplementedError, match="rollout"):
        eng.rollout(branches, [[0.0], [1.0], [2.0]])
    with pytest.raises(NotImplementedError, match="rank"):
        eng.rank([{"branch_id": "b-0", "score_fp32": -1.0}])


def test_world_engine_explicit_mock_mode_full_lifecycle_and_tie_break():
    eng = WorldEngine(None, state_schema=StateSchemaSpec.robojepa_22m(), backend="mock")
    caps = eng.capabilities()
    assert caps["mode"] == "mock"
    assert caps["supports_mock_rollout"] is True
    assert caps["supports_real_gpu_rollout"] is False

    root = eng.encode({"rgb": "placeholder"})
    branches = eng.fork(root, count=4)
    # Actions with identical squared norm test deterministic lowest-index tie-break.
    out = eng.rollout(branches, [[1.0], [0.0], [0.0], [2.0]])
    assert out["mode"] == "mock"
    assert out["real_gpu_executed"] is False
    ranked = eng.rank(out, objective="mean_neg_l1", top_k=3)
    assert ranked["tie_break"] == "lowest_index"
    assert [r["candidate_idx"] for r in ranked["ranked"]] == [1, 2, 0]


def test_existing_public_symbols_preserved():
    for sym in (
        "dlpack_desc",
        "dlpack_expect",
        "DL_CPU",
        "DL_CUDA",
        "DL_CUDA_MANAGED",
        "DLPACK_FLAG_BITMASK_READ_ONLY",
        "_NATIVE_AVAILABLE",
    ):
        assert hasattr(branchrt, sym)
