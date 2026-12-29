# Gate-1B / Gate-1C Verification Status

**Updated:** 2026-12-29
**Artifacts:**
- Stage 1B GB10 dense vs KV sweep (consolidated from 5 Spark runs on `2026-12-28`): [bench_kv_vs_dense_gb10.json](../../integrations/vjepa2_ac/bench_kv_vs_dense_gb10.json) (`bench_part1_droid_bf16.json` .. `bench_part5_droid_fp32.json`, raw log: [bench_kv_vs_dense.log](logs/bench_kv_vs_dense.log))
- Stage 1C GB10 snapshot/fork probe (`2026-12-28`): [cosmos3_snapshot_probe_gb10.json](../../integrations/cosmos3/cosmos3_snapshot_probe_gb10.json) (raw log: [cosmos3_snapshot_probe.log](logs/cosmos3_snapshot_probe.log))
- Stage 1B & 1C CPU test suites + rollout/KV wrappers (`2026-12-29`): [test_token_contract.py](../../integrations/vjepa2_ac/tests/test_token_contract.py), [jepa_wm_rollout_check.py](../../integrations/vjepa2_ac/jepa_wm_rollout_check.py), [cosmos3_kv_wrapper.py](../../integrations/cosmos3/cosmos3_kv_wrapper.py), [test_branch_isolation.py](../../integrations/cosmos3/tests/test_branch_isolation.py)
- Stage 1B GB10 real-checkpoint rollout (`2026-12-29`): [gb10_jepa_real_rollout.json](../stage1b/gb10_jepa_real_rollout.json)
- Stage 1C GB10 Cosmos3-Edge real-checkpoint probes (`2026-12-29`): [gb10_cosmos3_real_probe.json](../stage1c/gb10_cosmos3_real_probe.json) (stale-runtime negative control), [gb10_cosmos3_real_probe_diffusers044.json](../stage1c/gb10_cosmos3_real_probe_diffusers044.json) (first diffusers `0.44.0` proof), [gb10_cosmos3_real_probe_diffusers044_overlay.json](../stage1c/gb10_cosmos3_real_probe_diffusers044_overlay.json) (repeatable durable overlay proof)
- Cosmos3 diffusers `0.44.0` overlay reproducibility files: [requirements-diffusers044-overlay.txt](../../integrations/cosmos3/requirements-diffusers044-overlay.txt), [install_diffusers044_overlay.sh](../../integrations/cosmos3/install_diffusers044_overlay.sh)

---

## 1. Stage 1B — GB10 Dense vs. KV Microbenchmark (`NVIDIA GB10`, `torch 2.11.0+cu130`)

*Caveat: Uses synthetic random weights matching exact checkpoint/upstream dimensions (measures memory and kernel economics only, not task accuracy). `max_est_gib_guard = 24.0 GiB`.*

| Spec | `(H, B)` | Dense Eager (ms) | Dense Compiled (ms) | KV Static Buf (ms) | Speedup vs Eager / Compiled | Est KV (GiB) |
|---|---|---:|---:|---:|---:|---:|
| `jepa_wm_droid_bf16` (12L, `256` tok, AdaLN) | `(1, 64)` | `251.217` | `202.562` | `143.618` | `1.749×` / `1.410×` | `1.500` |
| `jepa_wm_droid_bf16` | `(1, 256)` | `997.324` | `785.689` | `542.847` | `1.837×` / `1.447×` | `6.000` |
| `jepa_wm_droid_bf16` | `(2, 256)` | `2570.813` | `2053.122` | `1072.416` | `2.397×` / `1.914×` | `9.000` |
| `jepa_wm_droid_bf16` | `(5, 256)` | `11133.331` | *guarded* | `2768.227` | `4.022×` / — | `18.000` |
| `vjepa2_ac_upstream_258_bf16` (24L, `258` tok) | `(1, 64)` | `433.824` | `422.678` | `236.992` | `1.831×` / `1.783×` | `3.023` |
| `vjepa2_ac_upstream_258_bf16` | `(1, 256)` | `1696.327` | `1685.631` | `916.066` | `1.852×` / `1.840×` | `12.094` |
| `vjepa2_ac_upstream_258_bf16` | `(2, 256)` | `4418.982` | `4359.892` | `1845.491` | `2.394×` / `2.362×` | `18.141` |
| `vjepa2_ac_upstream_258_bf16` | `(5, 64)` | `4894.640` | *guarded* | `1215.188` | `4.028×` / — | `9.070` |
| `vjepa2_ac_upstream_259_bf16` (24L, `259` tok) | `(5, 64)` | `10918.375` | *disabled* | `2666.225` | `4.095×` / — | `9.106` |

- **Equivalence & AdaLN-Zero caveat:**
  - `vjepa2_ac_upstream_258_bf16` and `259_bf16` (`use_adaln=False`) match dense block-causal attention within BF16 rounding (`max_abs_diff = 0.125` / `0.109` / `0.094`), and CPU FP32 tests in `test_token_contract.py` pass at `< 1e-5`.
  - `jepa_wm_droid` (`use_adaln=True`) shows `max_abs_diff = 1.4375` (`bf16`) / `1.5929` (`fp32`) when `cond` differs between context and candidate branches because AdaLN modulates context tokens too; fixed/per-token context conditioning restores `< 1e-5` equivalence (`test_token_contract.py`).
  - Cells with `est_kv > 24.0 GiB` (`B=256, H=5` at 24L = `36.28–36.42 GiB`, and `B=800` at 24L = `37.79–56.69 GiB`) were cleanly skipped by the Spark memory guard.

---

## 2. Stage 1C — `Cosmos3-Nano` Snapshot Probe (`NVIDIA GB10`, `torch 2.9.0+cu130`, `diffusers 0.39.0`)

- **CUDA Philox RNG fork:** `16 B` (`uint8`); restored sibling streams are bitwise equal across steps 1–2 and diverge cleanly when un-restored.
- **3× `UniPCMultistepScheduler` fork (`480×832`, 4 lat frames FP32):** `3,626,064 B` (`3.4581 MiB`); vision/sound/action continuations are bitwise equal (`parent_snapshot_unmodified = true`).
- **1-layer `Cosmos3OmniTransformer` UND KV + mRoPE:** `1,667,418,880` params (`3.139 GiB`), `4,096 B/tok/layer` (`144 KiB/tok` extrapolated across 36 layers), `cached_und_kv_vs_full_forward_max_abs_diff = 0.0`, `bf16_distinct_values_in_256_to_269 = 7` (confirming FP32 mRoPE requirement). Full 36-layer `Cosmos3-Nano` load remains deferred per unified-memory policy.
- **Real cached `AutoencoderKLWan` (`1.409 GB` BF16):** `encode 480×832 = 448.271 MiB` (`24/26` slots), `decode 480×832 = 1,359.192 MiB` (`32/34` slots, `peak_alloc_gib = 16.5854`); all branch restores bitwise equal (`"Rep"` vs `None` sentinels preserved).

---

## 3. Real-Checkpoint Validation & Remediated Cosmos3 Runtime (`2026-12-29`)

### Acceptance-gate assessment

- **T8 / Stage 1B:** acceptance is met. The token-contract tests are green locally and on Spark, and the required real-checkpoint rollout JSON is archived at [reports/stage1b/gb10_jepa_real_rollout.json](../stage1b/gb10_jepa_real_rollout.json).
- **T9 / Stage 1C:** acceptance is met for the checkpoint-load/patching probe specified in the execution plan. The branch-isolation tests are green locally and on Spark, and exact real-checkpoint probe JSONs are archived under [reports/stage1c/](../stage1c/). This validates exact Edge checkpoint/model key coverage and all-layer processor patchability; it is **not** an end-to-end video/action generation quality benchmark and does not claim a full 36-layer Cosmos3-Nano runtime load.

### Stage 1B — Real `jepa_wm_droid` rollout on GB10

Archived artifact: [gb10_jepa_real_rollout.json](../stage1b/gb10_jepa_real_rollout.json) (`NVIDIA GB10`, CUDA, 8 branches, horizon 3, 256 patches).

- Checkpoint structure exact: `176` tensors / `228,835,328` parameters, zero missing keys, zero unexpected keys, zero shape mismatches against `jepa_wm_droid_inspect.json`.
- FP32 repeat rollout, single-branch identical-action rollout, and batched identical branches 0/1 are all bitwise equal; divergent branch 0 vs 2 differs (`max_abs_diff = 0.8606183528900146`), confirming action sensitivity.
- BF16 repeat rollout, single-branch identical-action rollout, and batched identical branches 0/1 are all bitwise equal; divergent branch 0 vs 2 differs (`max_abs_diff = 0.8671875`).
- BF16 vs FP32 decision invariance: top-1 branch index `2` matches for both L1 and L2 scoring; full top-3 elite set `[2, 0, 1]` matches exactly (`3/3`, ratio `1.0`). Score max absolute differences are `0.0027648` (L1) and `0.0035065` (L2); latent max absolute difference is `0.0299029`.

### Stage 1C — Cosmos3-Edge real checkpoint probes on GB10

Archived artifacts:

1. [gb10_cosmos3_real_probe.json](../stage1c/gb10_cosmos3_real_probe.json) — stale-runtime negative control using the primary Cosmos3 venv's old diffusers lineage.
2. [gb10_cosmos3_real_probe_diffusers044.json](../stage1c/gb10_cosmos3_real_probe_diffusers044.json) — first successful isolated diffusers `0.44.0` proof (temporary `/tmp` target).
3. [gb10_cosmos3_real_probe_diffusers044_overlay.json](../stage1c/gb10_cosmos3_real_probe_diffusers044_overlay.json) — repeatable durable-overlay proof; use this as the canonical environment evidence.

The stale-runtime control loaded only partial structure: checkpoint keys `549`, model keys `628`, overlap `516`, checkpoint-only `33`, model-only `112`, `112` meta tensors materialized, and `semantic_checkpoint_validation_complete = false`. That outcome is retained as evidence rather than overwritten.

The diffusers `0.44.0` durable-overlay probe is green:

- runtime: Python `3.11.15`, torch `2.11.0+cu130`, diffusers `0.44.0`, transformers `5.27.1`, huggingface-hub `2.8.0`;
- diffusers origin: `/home/aimsgroupuol/AIMSgeneral/vendor/diffusers044-py311/diffusers/__init__.py`;
- Edge config/patched layers: `28/28`;
- checkpoint/model keys: `549/549`, overlap `549`;
- checkpoint-only/model-only keys: `0/0`;
- meta tensors materialized: `0`;
- `semantic_checkpoint_validation_complete = true`;
- Edge expected BF16 KV bytes/token: `114,688` (the separate 36-layer Nano reference remains `147,456`).

Constructor warnings for `backbone_type` and `temporal_compression_factor` are expected: upstream diffusers `0.44.0` supports the Edge/Nemotron dense/action constructor fields needed here (`hidden_act`, `qk_norm_for_text`, `use_und_k_norm_for_gen`, `action_gen`) but those two Omni pipeline/mRoPE fields are not transformer constructor fields. They are not evidence of checkpoint-load failure.

### Remediated environment path

Use the **non-mutating dependency overlay**, not an in-place upgrade of `~/AIMSgeneral/venv/cosmos3`:

```bash
bash integrations/cosmos3/install_diffusers044_overlay.sh
PYTHONPATH="$HOME/AIMSgeneral/vendor/diffusers044-py311"   "$HOME/AIMSgeneral/venv/cosmos3/bin/python"   integrations/cosmos3/cosmos3_kv_wrapper.py   --out reports/stage1c/gb10_cosmos3_real_probe_diffusers044_overlay.json
```

The installer uses the exact 42-package lock closure in [requirements-diffusers044-overlay.txt](../../integrations/cosmos3/requirements-diffusers044-overlay.txt), installs into `$HOME/AIMSgeneral/vendor/diffusers044-py311`, and verifies `diffusers=0.44.0`, `transformers=5.27.1`, and `huggingface_hub=2.8.0` before exit. It was rerun on Spark after installation: `Checked 42 packages` plus the overlay identity check passed. This keeps the existing Cosmos3 venv available for older pipeline work while making the Stage 1C runtime reproducible.

### Remaining scope boundary

The CPU/GPU snapshot and isolation evidence covers all six `StateSchema` roles (`und_text_kv`, `gen_clean_kv`, `active_noisy_chunk`, `rng_state`, `scheduler_step`, `vae_conv_state`) through contract tests, mocks, 1-layer measurements, scheduler/RNG replay, and real VAE cache probes. The new Edge result closes the real-checkpoint loading/version-compatibility gap for Stage 1C. It does **not** yet measure multi-branch generation quality or execute a full 36-layer Cosmos3-Nano generation rollout; those are later-stage experiments, not blockers to the stated T8/T9 acceptance gates.
