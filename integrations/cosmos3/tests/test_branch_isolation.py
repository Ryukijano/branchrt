"""CPU isolation & contract tests for Stage 1C (Cosmos3 snapshot & UND KV wrapper).

Runs purely on CPU without CUDA or ``diffusers`` installed.
"""
from __future__ import annotations

import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, List, Optional

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
_BRANCHRT_PY = _REPO_ROOT / "crates" / "branchrt-py" / "python"
_COSMOS3_DIR = Path(__file__).resolve().parents[1]

for _p in (_BRANCHRT_PY, _COSMOS3_DIR):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from branchrt.api import ComponentSchema, OptimizationLayer, StateSchemaSpec  # noqa: E402
from cosmos3_kv_wrapper import (  # noqa: E402
    COSMOS3_NANO_BYTES_PER_TOKEN,
    Cosmos3BranchSnapshot,
    Cosmos3UndKvCache,
    MockCosmos3TwoWayAttn,
    compute_1d_rope_fp32,
    patch_cosmos3_und_kv,
    restore_cuda_rng,
    restore_unipc,
    restore_vae_feat_map,
    snapshot_cuda_rng,
    snapshot_unipc,
    snapshot_vae_feat_map,
    unipc_state_bytes,
)


class MockUniPCMultistepScheduler:
    """Lightweight CPU mock matching diffusers ``UniPCMultistepScheduler`` state fields."""

    def __init__(self, solver_order: int = 2, num_steps: int = 5) -> None:
        self.solver_order = solver_order
        self.num_inference_steps = num_steps
        self.timesteps = torch.linspace(900.0, 100.0, num_steps, dtype=torch.float32)
        self.sigmas = torch.linspace(10.0, 0.147, num_steps + 1, dtype=torch.float32)
        self.model_outputs: List[Optional[torch.Tensor]] = [None] * solver_order
        self.timestep_list: List[Optional[torch.Tensor]] = [None] * solver_order
        self.last_sample: Optional[torch.Tensor] = None
        self.lower_order_nums: int = 0
        self.this_order: int = 1
        self._step_index: Optional[int] = None
        self._begin_index: Optional[int] = 0

    def step(
        self,
        model_output: torch.Tensor,
        timestep: torch.Tensor,
        sample: torch.Tensor,
    ) -> torch.Tensor:
        if self._step_index is None:
            self._step_index = 0
        # Shift multistep buffers identically to UniPC multistep history tracking
        for i in range(self.solver_order - 1):
            self.model_outputs[i] = self.model_outputs[i + 1]
            self.timestep_list[i] = self.timestep_list[i + 1]
        self.model_outputs[-1] = model_output.detach().clone()
        self.timestep_list[-1] = timestep.detach().clone() if isinstance(timestep, torch.Tensor) else timestep

        self.this_order = min(self.solver_order, self.lower_order_nums + 1)
        prev_out = self.model_outputs[-2] if self.model_outputs[-2] is not None else model_output
        dt = (self.sigmas[self._step_index + 1] - self.sigmas[self._step_index]) * 0.05
        next_sample = sample + dt * (0.75 * model_output + 0.25 * prev_out)
        self.last_sample = sample.detach().clone()
        if self.lower_order_nums < self.solver_order:
            self.lower_order_nums += 1
        self._step_index += 1
        return next_sample


def test_cosmos3_nano_schema_and_active_noisy_chunk_fail_closed():
    schema = StateSchemaSpec.cosmos3_nano(dtype="bf16")
    assert schema.model_name == "cosmos3-nano"
    assert schema.layer == OptimizationLayer.PERSISTENT_EXECUTION
    assert [c.name for c in schema.components] == [
        "und_text_kv",
        "gen_clean_kv",
        "active_noisy_chunk",
        "rng_state",
        "scheduler_step",
        "vae_conv_state",
    ]

    und = schema.component("und_text_kv")
    assert und.kind == "text_conditioning_kv"
    assert und.read_only_after_init is True
    assert und.prefix_invariance == "exact_causal"
    assert und.fork_semantics == "share_plus_append_paged"
    assert und.bytes_per_branch == 0
    assert und.shared_prefix_bytes > 0

    gen_clean = schema.component("gen_clean_kv")
    assert gen_clean.exact_page_aligned is True
    assert gen_clean.tokens_per_unit == 256
    assert gen_clean.page_tokens == 16

    noisy = schema.component("active_noisy_chunk")
    assert noisy.kind == "active_noisy_chunk"
    assert noisy.prefix_invariance == "non_shareable"
    assert noisy.fork_semantics == "dense_snapshot"
    assert noisy.read_only_after_init is False

    # ActiveNoisyChunk MUST reject read_only_after_init=True
    with pytest.raises(ValueError, match="active_noisy_chunk.*read_only_after_init"):
        ComponentSchema(
            name="active_noisy_chunk",
            kind="active_noisy_chunk",
            dtype="bf16",
            prefix_invariance="non_shareable",
            fork_semantics="dense_snapshot",
            bytes_per_branch=4096,
            read_only_after_init=True,
        ).validate()

    # ActiveNoisyChunk MUST reject SharePlusAppendPaged
    with pytest.raises(ValueError, match="active_noisy_chunk.*share_plus_append_paged"):
        ComponentSchema(
            name="active_noisy_chunk",
            kind="active_noisy_chunk",
            dtype="bf16",
            prefix_invariance="non_shareable",
            fork_semantics="share_plus_append_paged",
            bytes_per_branch=4096,
            tokens_per_unit=256,
            page_tokens=16,
        ).validate()

    # ActiveNoisyChunk MUST reject shareable prefix_invariance mid-chunk
    with pytest.raises(ValueError, match="active_noisy_chunk.*non_shareable"):
        ComponentSchema(
            name="active_noisy_chunk",
            kind="active_noisy_chunk",
            dtype="bf16",
            prefix_invariance="block_causal_committed",
            fork_semantics="dense_snapshot",
            bytes_per_branch=4096,
        ).validate()


def test_vae_feat_map_preserves_rep_vs_none_and_isolates_mutations():
    # Mirror AutoencoderKLWan mixed slots: None, "Rep" sentinel, and tensors
    t0 = torch.arange(12, dtype=torch.bfloat16).reshape(1, 3, 2, 2)
    t1 = torch.ones(1, 4, 2, 3, dtype=torch.bfloat16) * 2.5
    orig: List[Any] = [None, "Rep", t0, "Rep", None, t1]

    parent_snap = snapshot_vae_feat_map(orig)
    # Mutating original source tensor after snapshot does not corrupt parent_snap
    t0.fill_(-123.0)
    assert float(parent_snap[2].sum().item()) == float(torch.arange(12, dtype=torch.bfloat16).sum().item())

    branch_a = restore_vae_feat_map(parent_snap)
    branch_b = restore_vae_feat_map(parent_snap)

    # Strictly preserve "Rep" vs None sentinels (never coerce "Rep" to None)
    assert branch_a[0] is None and branch_b[0] is None
    assert branch_a[1] == "Rep" and isinstance(branch_a[1], str)
    assert branch_a[3] == "Rep" and isinstance(branch_a[3], str)
    assert branch_a[4] is None
    assert branch_b[1] == "Rep" and branch_b[3] == "Rep"

    # Mutating branch_a tensors in-place MUST NEVER mutate parent_snap or branch_b
    branch_a[2].fill_(999.0)
    branch_a[5].add_(50.0)
    assert not torch.equal(branch_a[2], parent_snap[2])
    assert torch.equal(branch_b[2], parent_snap[2])
    assert torch.equal(branch_b[5], parent_snap[5])

    # Unexpected slot types fail closed
    with pytest.raises(TypeError, match="unexpected VAE cache slot"):
        snapshot_vae_feat_map([None, 12345])  # type: ignore[list-item]


def test_und_kv_cache_byte_accounting_and_read_only_fork_invariance():
    # Exact 36-layer Cosmos3-Nano dims: 36 * 2 * 8 * 128 * 2 == 147,456 B/token (144 KiB/tok)
    assert Cosmos3UndKvCache.expected_bytes_per_token(
        num_layers=36,
        num_key_value_heads=8,
        head_dim=128,
        dtype=torch.bfloat16,
    ) == 147_456
    assert COSMOS3_NANO_BYTES_PER_TOKEN == 36 * 2 * 8 * 128 * 2 == 144 * 1024

    cache_36l = Cosmos3UndKvCache.allocate_zeros(
        und_len=16,
        num_layers=36,
        num_key_value_heads=8,
        head_dim=128,
        dtype=torch.bfloat16,
        cfg_mode="cond",
    )
    assert cache_36l.bytes_per_token_per_layer() == 4096
    assert cache_36l.bytes_per_token() == 147_456
    assert cache_36l.actual_bytes() == 16 * 147_456
    assert all((not k.requires_grad) and (not v.requires_grad) for k, v in cache_36l.layers)
    with pytest.raises(FrozenInstanceError):
        cache_36l.und_len = 99  # type: ignore[misc]

    # Pure-PyTorch two-way attention test (MockCosmos3TwoWayAttn + Cosmos3CachedUndAttnProcessor)
    torch.manual_seed(17)
    attn = MockCosmos3TwoWayAttn(
        hidden_size=128,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
    ).eval()
    layer = torch.nn.Module()
    layer.self_attn = attn
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([layer])

    und_len, gen_len = 12, 8
    und_hidden = torch.randn(1, und_len, 128, dtype=torch.float32)
    gen_base = torch.randn(1, gen_len, 128, dtype=torch.float32)
    cos_u, sin_u = compute_1d_rope_fp32(torch.arange(und_len), 16, out_dtype=torch.float32)
    cos_g, sin_g = compute_1d_rope_fp32(torch.arange(und_len, und_len + gen_len), 16, out_dtype=torch.float32)

    with torch.inference_mode():
        # Reference full uncached two-way attention
        _, ref_gen_out = attn.processor.forward_two_way(
            attn,
            und_hidden=und_hidden,
            gen_hidden=gen_base,
            cos_und=cos_u,
            sin_und=sin_u,
            cos_gen=cos_g,
            sin_gen=sin_g,
        )

        # Capture UND KV once
        handle = patch_cosmos3_und_kv(model, cfg_mode="cond", mode="capture_und")
        _, cap_gen_out = attn.processor.forward_two_way(
            attn,
            und_hidden=und_hidden,
            gen_hidden=gen_base,
            cos_und=cos_u,
            sin_und=sin_u,
            cos_gen=cos_g,
            sin_gen=sin_g,
        )
        und_kv = handle.kv_store.finalize()
        fp_before = und_kv.fingerprint()
        assert float((ref_gen_out - cap_gen_out).abs().max().item()) < 1e-5

        # Fork two Cosmos3BranchSnapshot branches sharing ONE Cosmos3UndKvCache instance
        root_snap = Cosmos3BranchSnapshot(
            und_kv=und_kv,
            active_noisy_chunk={
                "vision_latents": gen_base.clone(),
                "action_latents": torch.zeros(1, 4, 64),
            },
            branch_id="root",
        )
        br_a, br_b = root_snap.fork(2, branch_ids=["br_a", "br_b"])
        assert br_a.und_kv is und_kv
        assert br_b.und_kv is und_kv

        handle.set_mode("reuse_und", kv_cache=br_a.und_kv)
        _, out_a = attn.processor.forward_two_way(
            attn,
            und_hidden=None,
            gen_hidden=br_a.active_noisy_chunk["vision_latents"],
            cos_gen=cos_g,
            sin_gen=sin_g,
        )
        handle.set_mode("reuse_und", kv_cache=br_b.und_kv)
        _, out_b = attn.processor.forward_two_way(
            attn,
            und_hidden=None,
            gen_hidden=br_b.active_noisy_chunk["vision_latents"],
            cos_gen=cos_g,
            sin_gen=sin_g,
        )
        assert float((ref_gen_out - out_a).abs().max().item()) < 1e-5
        assert torch.equal(out_a, out_b)

        # Diverge branch B's noisy chunk / action tensor; verify clean divergence & zero contamination
        br_b.active_noisy_chunk["vision_latents"][0, 0, 0] += 0.75
        br_b.active_noisy_chunk["action_latents"][0, 0, 0] = 3.14
        _, out_b_div = attn.processor.forward_two_way(
            attn,
            und_hidden=None,
            gen_hidden=br_b.active_noisy_chunk["vision_latents"],
            cos_gen=cos_g,
            sin_gen=sin_g,
        )
        _, out_a_after = attn.processor.forward_two_way(
            attn,
            und_hidden=None,
            gen_hidden=br_a.active_noisy_chunk["vision_latents"],
            cos_gen=cos_g,
            sin_gen=sin_g,
        )
        assert float((out_a - out_b_div).abs().max().item()) > 1e-3
        assert torch.equal(out_a, out_a_after)
        assert float(br_a.active_noisy_chunk["action_latents"].abs().max().item()) == 0.0
        assert und_kv.fingerprint() == fp_before
        handle.unpatch()


def test_unipc_scheduler_snapshot_restore_isolation():
    sched = MockUniPCMultistepScheduler(solver_order=2, num_steps=5)
    torch.manual_seed(99)
    sample = torch.randn(1, 48, 2, 8, 8, dtype=torch.float32)

    for step_idx in range(2):
        t = sched.timesteps[step_idx]
        vel = torch.sin(sample * 0.1 + float(step_idx))
        sample = sched.step(vel, t, sample)

    parent_snap = snapshot_unipc(sched)
    assert parent_snap["_step_index"] == 2
    assert parent_snap["lower_order_nums"] == 2
    assert all(x is not None for x in parent_snap["model_outputs"])
    expected_bytes = unipc_state_bytes(parent_snap)
    assert expected_bytes > 3 * sample.numel() * sample.element_size()

    # Branch A and Branch B restore independently and run identical steps 2..4
    sched_a = MockUniPCMultistepScheduler(solver_order=2, num_steps=5)
    sched_b = MockUniPCMultistepScheduler(solver_order=2, num_steps=5)
    sched_c = MockUniPCMultistepScheduler(solver_order=2, num_steps=5)
    restore_unipc(sched_a, parent_snap)
    restore_unipc(sched_b, parent_snap)
    restore_unipc(sched_c, parent_snap)

    sa, sb, sc = sample.clone(), sample.clone(), sample.clone()
    for step_idx in range(2, 5):
        t = sched_a.timesteps[step_idx]
        sa = sched_a.step(sa * 0.05, t, sa)
        sb = sched_b.step(sb * 0.05, t, sb)
        sc = sched_c.step(sc * 0.05 + 0.02, t, sc)

    # Mutate sched_c buffer in-place to confirm zero aliasing back into parent_snap / A / B
    sched_c.model_outputs[-1].fill_(9999.0)
    assert torch.equal(sa, sb)
    assert torch.equal(sched_a.model_outputs[-1], sched_b.model_outputs[-1])
    assert torch.equal(sched_a.last_sample, sched_b.last_sample)
    assert float((sa - sc).abs().max().item()) > 1e-3
    assert parent_snap["_step_index"] == 2
    assert not torch.equal(parent_snap["model_outputs"][-1], sched_c.model_outputs[-1])


def test_cosmos3_branch_snapshot_fork_and_rng_isolation():
    und_kv = Cosmos3UndKvCache.allocate_zeros(
        und_len=4,
        num_layers=2,
        num_key_value_heads=2,
        head_dim=16,
        dtype=torch.bfloat16,
    )
    sched = MockUniPCMultistepScheduler(solver_order=2, num_steps=4)
    vis = torch.ones(1, 48, 2, 4, 4, dtype=torch.float32)
    vis = sched.step(vis * 0.1, sched.timesteps[0], vis)

    torch.manual_seed(777)
    rng = snapshot_cuda_rng(device="cpu")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA is unavailable"):
            snapshot_cuda_rng(device="cuda")

    root = Cosmos3BranchSnapshot(
        und_kv=und_kv,
        active_noisy_chunk={"vision": vis.clone()},
        rng_state=rng,
        rng_backend="cpu",
        schedulers={"vision": snapshot_unipc(sched)},
        vae_enc_feat_map=[None, torch.ones(1, 4, 2, 4, 4)],
        vae_dec_feat_map=["Rep", torch.ones(1, 8, 2, 4, 4)],
        mrope_state={"temporal_offset": 0, "fps": 24.0},
        conditioning_state={"domain_id": 0, "raw_action_dim_resolved": 7},
        branch_id="root",
    )

    branches = root.fork(3)
    assert len(branches) == 3
    assert all(b.und_kv is und_kv for b in branches)
    assert all(b.vae_dec_feat_map[0] == "Rep" for b in branches)

    # Restore RNG in branch 0 and branch 1 -> identical random draws; mutate branch 2 -> isolated
    restore_cuda_rng(branches[0].rng_state, device="cpu")
    draw0 = torch.randn(8)
    restore_cuda_rng(branches[1].rng_state, device="cpu")
    draw1 = torch.randn(8)
    assert torch.equal(draw0, draw1)

    branches[2].active_noisy_chunk["vision"].zero_()
    branches[2].vae_dec_feat_map[1].fill_(55.0)
    assert float(branches[0].active_noisy_chunk["vision"].abs().sum().item()) > 0.0
    assert float(branches[0].vae_dec_feat_map[1].max().item()) == 1.0

    bd = root.byte_breakdown()
    assert bd["shared_und_kv_bytes"] == und_kv.actual_bytes()
    assert bd["per_branch_active_noisy_bytes"] == vis.numel() * vis.element_size()
    assert bd["per_branch_vae_dec_bytes"] == 8 * 2 * 4 * 4 * 4
    assert bd["per_branch_total_bytes"] > bd["per_branch_active_noisy_bytes"]
