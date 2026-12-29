"""CPU contract & equivalence tests for Stage 1B (V-JEPA 2-AC / jepa_wm_droid).

Runs purely on CPU without CUDA or pip-installed ``branchrt``.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
_BRANCHRT_PY = _REPO_ROOT / "crates" / "branchrt-py" / "python"
_VJEPA_DIR = Path(__file__).resolve().parents[1]

for _p in (_BRANCHRT_PY, _VJEPA_DIR):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from branchrt.api import (  # noqa: E402
    VJEPA2_AC_KV_PAGE_TOKENS,
    VJEPA2_AC_TOKENS_NO_EXTRINSICS,
    VJEPA2_AC_TOKENS_WITH_EXTRINSICS,
    VJEPA2_AC_VISUAL_PATCHES,
    ComponentSchema,
    OptimizationLayer,
    StateSchemaSpec,
    WorldEngine,
)
from bench_kv_vs_dense import JepaBlock, build_block_causal_mask  # noqa: E402
from jepa_wm_rollout_check import (  # noqa: E402
    EXPECTED_NUM_PARAMS,
    EXPECTED_NUM_TENSORS,
    JepaWmDroidPredictor,
    compare_decision_invariance,
    verify_state_dict_against_inspect_json,
)


def test_vjepa2_ac_schema_token_counts_padding_and_fail_closed():
    assert VJEPA2_AC_VISUAL_PATCHES == 256
    assert VJEPA2_AC_TOKENS_NO_EXTRINSICS == 258
    assert VJEPA2_AC_TOKENS_WITH_EXTRINSICS == 259
    assert VJEPA2_AC_KV_PAGE_TOKENS == 16

    for has_ext, expected_tok, expected_name in (
        (False, 258, "vjepa2-ac"),
        (True, 259, "vjepa2-ac-ext"),
    ):
        schema = StateSchemaSpec.vjepa2_ac(has_extrinsics=has_ext, dtype="bf16")
        assert schema.model_name == expected_name
        assert schema.layer == OptimizationLayer.BRANCHED_PLANNING
        assert schema.has_shareable_prefix() is True

        kv = schema.component("kv_cache")
        assert kv.tokens_per_unit == expected_tok
        assert kv.page_tokens == 16
        assert kv.padded_tokens_per_unit == 272  # ceil(258/16)*16 == ceil(259/16)*16 == 17*16
        assert kv.exact_page_aligned is False
        assert kv.prefix_invariance == "block_causal_committed"
        assert kv.fork_semantics == "share_plus_append_paged"

        expected_unit_bytes = 2 * 12 * 16 * 272 * 64 * 2
        assert kv.shared_prefix_bytes == expected_unit_bytes
        assert kv.bytes_per_branch == 3 * expected_unit_bytes

        pose = schema.component("pose_action_state")
        assert pose.prefix_invariance == "non_shareable"
        assert pose.fork_semantics == "dense_snapshot"

        # Falsely claiming exact_page_aligned=True for 258 or 259 tokens must fail closed.
        bad_aligned = ComponentSchema(
            name="kv_cache",
            kind="kv_cache",
            dtype="bf16",
            prefix_invariance="block_causal_committed",
            fork_semantics="share_plus_append_paged",
            bytes_per_branch=expected_unit_bytes,
            tokens_per_unit=expected_tok,
            page_tokens=16,
            padded_tokens_per_unit=272,
            alignment=128,
            exact_page_aligned=True,
        )
        with pytest.raises(ValueError, match="exact_page_aligned"):
            bad_aligned.validate()

        # Omitting padded_tokens_per_unit when tokens_per_unit % 16 != 0 must fail closed.
        bad_unpadded = ComponentSchema(
            name="kv_cache",
            kind="kv_cache",
            dtype="bf16",
            prefix_invariance="block_causal_committed",
            fork_semantics="share_plus_append_paged",
            bytes_per_branch=expected_unit_bytes,
            tokens_per_unit=expected_tok,
            page_tokens=16,
            padded_tokens_per_unit=None,
            alignment=128,
            exact_page_aligned=False,
        )
        with pytest.raises(ValueError, match="padded_tokens_per_unit"):
            bad_unpadded.validate()


@pytest.mark.parametrize("has_extrinsics", [False, True])
def test_world_engine_vjepa2_ac_encode_and_fork_metadata(has_extrinsics: bool):
    schema = StateSchemaSpec.vjepa2_ac(has_extrinsics=has_extrinsics, dtype="bf16")
    eng = WorldEngine(object(), state_schema=schema, memory_budget=4 << 30, backend="auto")

    caps = eng.capabilities()
    assert caps["mode"] == "schema"
    assert caps["supports_prefix_share_metadata"] is True
    assert caps["supports_real_gpu_rollout"] is False
    assert caps["schema_name"] == ("vjepa2-ac-ext" if has_extrinsics else "vjepa2-ac")

    root = eng.encode({"rgb": "frame_0", "action": [0.0] * 7})
    assert root.frozen is True
    assert root.parent_id is None
    assert root.schema_name == schema.model_name
    assert root.metadata["obs_keys"] == ["action", "rgb"]

    branches = eng.fork(root, count=4)
    assert len(branches) == 4
    for idx, br in enumerate(branches):
        assert br.frozen is False
        assert br.parent_id == root.state_id
        assert br.schema_name == schema.model_name
        assert br.metadata["branch_index"] == idx
        assert br.metadata["prefix_shared_metadata"] is True

    with pytest.raises(NotImplementedError, match="rollout"):
        eng.rollout(branches, [[0.0]] * 4)
    with pytest.raises(NotImplementedError, match="rank"):
        eng.rank([{"branch_id": b.state_id, "score_fp32": -1.0} for b in branches])


@pytest.mark.parametrize("tpu", [258, 259])
def test_block_causal_dense_vs_kv_equivalence_258_and_259_cpu(tpu: int):
    """Exact equivalence between dense block-causal and KV-cached prefix+step for use_adaln=False."""
    torch.manual_seed(7)
    dim = 64
    num_heads = 4
    num_layers = 2
    ctx_units = 1
    horizon = 2
    bsz = 3

    blocks = torch.nn.ModuleList(
        [JepaBlock(dim=dim, num_heads=num_heads, mlp_ratio=4.0, use_adaln=False) for _ in range(num_layers)]
    ).eval()
    final_norm = torch.nn.LayerNorm(dim).eval()

    ctx = torch.randn(1, ctx_units * tpu, dim, dtype=torch.float32)
    step_units = [torch.randn(bsz, tpu, dim, dtype=torch.float32) for _ in range(horizon)]
    full_seq = torch.cat([ctx.expand(bsz, -1, -1)] + step_units, dim=1)
    mask = build_block_causal_mask(ctx_units + horizon, tpu, torch.device("cpu"), torch.float32)

    with torch.inference_mode():
        # 1. Dense block-causal forward over full [ctx, unit_0, unit_1]
        y_dense = full_seq
        for blk in blocks:
            y_dense = blk.forward_dense(y_dense, mask, cond=None)
        y_dense = final_norm(y_dense)[:, ctx_units * tpu :, :]

        # 2. KV-cached prefix (B=1 -> expand to B) + incremental cat steps
        x_p = ctx
        k_past, v_past = [], []
        for blk in blocks:
            x_p, kp, vp = blk.forward_step_kv(x_p, None, None, cond=None, use_static_buf=False)
            k_past.append(kp.expand(bsz, -1, -1, -1))
            v_past.append(vp.expand(bsz, -1, -1, -1))

        y_cat_steps = []
        for h in range(horizon):
            x_h = step_units[h]
            new_k, new_v = [], []
            for li, blk in enumerate(blocks):
                x_h, ka, va = blk.forward_step_kv(
                    x_h, k_past[li], v_past[li], cond=None, use_static_buf=False
                )
                new_k.append(ka)
                new_v.append(va)
            k_past, v_past = new_k, new_v
            y_cat_steps.append(final_norm(x_h))
        y_kv_cat = torch.cat(y_cat_steps, dim=1)

        # 3. Preallocated static KV buffer mode
        total_t = (ctx_units + horizon) * tpu
        head_dim = dim // num_heads
        static_k = [torch.empty(bsz, num_heads, total_t, head_dim) for _ in range(num_layers)]
        static_v = [torch.empty(bsz, num_heads, total_t, head_dim) for _ in range(num_layers)]
        x_s = ctx
        t_ctx = ctx_units * tpu
        for li, blk in enumerate(blocks):
            x_s, kp, vp = blk.forward_step_kv(x_s, None, None, cond=None, use_static_buf=False)
            static_k[li][:, :, :t_ctx, :] = kp
            static_v[li][:, :, :t_ctx, :] = vp

        y_static_steps = []
        for h in range(horizon):
            off = t_ctx + h * tpu
            x_h = step_units[h]
            for li, blk in enumerate(blocks):
                x_h, _, _ = blk.forward_step_kv(
                    x_h,
                    None,
                    None,
                    cond=None,
                    use_static_buf=True,
                    static_k=static_k[li],
                    static_v=static_v[li],
                    offset=off,
                )
            y_static_steps.append(final_norm(x_h))
        y_kv_static = torch.cat(y_static_steps, dim=1)

        assert float((y_dense - y_kv_cat).abs().max().item()) < 1e-5
        assert float((y_dense - y_kv_static).abs().max().item()) < 1e-5

        # 4. Token contract check: perturbing a_t (token 0 of unit 0) changes ALL
        # visual patches x_{t,0..255} in unit 0, while perturbing unit 1 does NOT affect unit 0.
        step_units_act_mod = [u.clone() for u in step_units]
        step_units_act_mod[0][:, 0, :] += 1.0  # perturb action token a_0 only
        full_act_mod = torch.cat([ctx.expand(bsz, -1, -1)] + step_units_act_mod, dim=1)
        y_act_mod = full_act_mod
        for blk in blocks:
            y_act_mod = blk.forward_dense(y_act_mod, mask, cond=None)
        y_act_mod = final_norm(y_act_mod)[:, ctx_units * tpu :, :]

        # Visual patch slice in unit 0 starts after [a, s] (2) or [a, s, e] (3)
        patch_start = tpu - 256
        unit0_patches_orig = y_dense[:, patch_start:tpu, :]
        unit0_patches_mod = y_act_mod[:, patch_start:tpu, :]
        per_patch_max_diff = (unit0_patches_orig - unit0_patches_mod).abs().max(dim=-1).values
        assert float(per_patch_max_diff.min().item()) > 0.0

        # Future unit perturbation leaves unit 0 bitwise unchanged (block-causal).
        step_units_future_mod = [u.clone() for u in step_units]
        step_units_future_mod[1] += 2.5
        full_fut_mod = torch.cat([ctx.expand(bsz, -1, -1)] + step_units_future_mod, dim=1)
        y_fut_mod = full_fut_mod
        for blk in blocks:
            y_fut_mod = blk.forward_dense(y_fut_mod, mask, cond=None)
        y_fut_mod = final_norm(y_fut_mod)[:, ctx_units * tpu :, :]
        assert torch.equal(y_dense[:, :tpu, :], y_fut_mod[:, :tpu, :])


def test_adaln_zero_caveat_breaks_naive_kv_cache_unless_context_fixed():
    """Documents & tests the AdaLN-Zero caveat observed in jepa_wm_droid.

    In AdaLN-Zero blocks, ``cond`` modulates ALL sequence tokens in a dense pass.
    If prefix context KV is cached under ``cond_ctx`` while candidate branches step
    with divergent ``cond_branch != cond_ctx``, naive prefix KV caching diverges from
    dense evaluation under ``cond_branch``. Exactness holds only when conditioning is
    fixed/shared (``cond_branch == cond_ctx``) or applied per-token with fixed ctx cond.
    """
    torch.manual_seed(11)
    dim = 64
    num_heads = 4
    num_layers = 2
    tpu = 256
    bsz = 2

    blocks = torch.nn.ModuleList(
        [JepaBlock(dim=dim, num_heads=num_heads, mlp_ratio=4.0, use_adaln=True) for _ in range(num_layers)]
    ).eval()
    final_norm = torch.nn.LayerNorm(dim).eval()

    ctx = torch.randn(1, tpu, dim)
    branch_in = torch.randn(bsz, tpu, dim)
    cond_ctx = torch.zeros(1, 1, dim)  # e.g. zero/fixed context action conditioning
    cond_branch = torch.randn(bsz, 1, dim)  # divergent candidate actions per branch
    mask = build_block_causal_mask(2, tpu, torch.device("cpu"), torch.float32)

    with torch.inference_mode():
        # Dense pass modulated globally by cond_branch (including ctx tokens)
        full_seq = torch.cat([ctx.expand(bsz, -1, -1), branch_in], dim=1)
        y_dense_branch_cond = full_seq
        for blk in blocks:
            y_dense_branch_cond = blk.forward_dense(y_dense_branch_cond, mask, cond=cond_branch)
        y_dense_branch_cond = final_norm(y_dense_branch_cond)[:, tpu:, :]

        # Naive prefix KV cache: ctx prefilled under cond_ctx, branch stepped under cond_branch
        x_p = ctx
        kl, vl = [], []
        for blk in blocks:
            x_p, kp, vp = blk.forward_step_kv(x_p, None, None, cond=cond_ctx)
            kl.append(kp.expand(bsz, -1, -1, -1))
            vl.append(vp.expand(bsz, -1, -1, -1))
        x_b = branch_in
        for li, blk in enumerate(blocks):
            x_b, _, _ = blk.forward_step_kv(x_b, kl[li], vl[li], cond=cond_branch)
        y_naive_kv = final_norm(x_b)

        # Divergent conditioning between ctx and branch breaks naive KV vs global-cond dense!
        mismatch = float((y_dense_branch_cond - y_naive_kv).abs().max().item())
        assert mismatch > 1e-2

        # Exactness recovers when context & step share the same fixed conditioning (cond_ctx).
        cond_fixed = cond_ctx.expand(bsz, -1, -1)
        y_dense_fixed = full_seq
        for blk in blocks:
            y_dense_fixed = blk.forward_dense(y_dense_fixed, mask, cond=cond_fixed)
        y_dense_fixed = final_norm(y_dense_fixed)[:, tpu:, :]

        x_b_fixed = branch_in
        for li, blk in enumerate(blocks):
            x_b_fixed, _, _ = blk.forward_step_kv(x_b_fixed, kl[li], vl[li], cond=cond_fixed)
        y_kv_fixed = final_norm(x_b_fixed)
        assert float((y_dense_fixed - y_kv_fixed).abs().max().item()) < 1e-5

        # Also verify per-token AdaLN dense (cond_ctx on ctx slice, cond_branch on branch slice)
        # matches KV-cached prefix (cond_ctx) + branch step (cond_branch).
        per_tok_cond = torch.cat(
            [cond_ctx.expand(bsz, tpu, -1), cond_branch.expand(bsz, tpu, -1)], dim=1
        )
        y_dense_pertok = full_seq
        for blk in blocks:
            y_dense_pertok = blk.forward_dense(y_dense_pertok, mask, cond=per_tok_cond)
        y_dense_pertok = final_norm(y_dense_pertok)[:, tpu:, :]
        assert float((y_dense_pertok - y_naive_kv).abs().max().item()) < 1e-5


def test_jepa_wm_droid_predictor_matches_inspect_json_and_decision_invariance():
    """Verifies JepaWmDroidPredictor keys/params match jepa_wm_droid_inspect.json."""
    model = JepaWmDroidPredictor(num_heads=16)
    assert len(model.state_dict()) == EXPECTED_NUM_TENSORS
    assert sum(p.numel() for p in model.parameters()) == EXPECTED_NUM_PARAMS

    inspect_json = _VJEPA_DIR / "jepa_wm_droid_inspect.json"
    if inspect_json.exists():
        parity = verify_state_dict_against_inspect_json(model, inspect_json)
        assert parity["verified"] is True, parity
        assert parity["missing_keys"] == []
        assert parity["unexpected_keys"] == []
        assert parity["shape_mismatches"] == {}

    # Smoke-check compare_decision_invariance ranking metrics on synthetic predictions
    pred_fp32 = torch.tensor(
        [
            [[1.0, 1.0], [1.0, 1.0]],
            [[0.1, 0.1], [0.1, 0.1]],
            [[0.0, 0.0], [0.0, 0.0]],
            [[2.0, 2.0], [2.0, 2.0]],
        ],
        dtype=torch.float32,
    )
    pred_bf16 = pred_fp32.to(torch.bfloat16)
    goal = torch.zeros(1, 2, 2, dtype=torch.float32)
    inv = compare_decision_invariance(pred_fp32, pred_bf16, goal, top_k=2)
    assert inv["l1"]["fp32_top1_idx"] == 2
    assert inv["l1"]["bf16_top1_idx"] == 2
    assert inv["l1"]["top1_match"] is True
    assert inv["l1"]["elite_overlap_ratio"] == 1.0
    assert inv["l2"]["top1_match"] is True
    assert inv["l2"]["elite_overlap_ratio"] == 1.0
