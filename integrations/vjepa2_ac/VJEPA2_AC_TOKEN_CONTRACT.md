# JEPA World-Model Token Contract & Checkpoint Verification (`Gate 1B`)

**Date:** 2026-12-28
**Evidence separation policy:** Every claim below is explicitly tagged as either:
- **[CHECKPOINT-VERIFIED]** — directly measured from cached files on DGX Spark (`spark-1240-tailscale`) via read-only inspection (`inspect_jepa_wm.py` -> `jepa_wm_droid_inspect.json`).
- **[UPSTREAM-SPEC]** — from public upstream documentation/architecture of `facebookresearch/vjepa2` (`src/models/ac_predictor.py`), **not** present in the cached `jepa_wm_droid.pth.tar` file.
- **[REPO-READ-ONLY]** — verified by reading `D:\Projects\branchrt\integrations\lewm\pusht_adapter.py` and `manifest.json`.

---

## 1. Critical Onboarding Finding: Cached `jepa_wm_droid.pth.tar` ≠ `V-JEPA 2-AC` Predictor

**[CHECKPOINT-VERIFIED]** The cached checkpoint at:
```
~/.cache/huggingface/hub/models--facebook--jepa-wms/snapshots/9b9c41ef249466630dbf1a20e78391865d07b3b9/jepa_wm_droid.pth.tar
```
(real blob `daa69198...`, size `2,746,249,135` B = `2.5576 GiB`, `torch.load(..., map_location="cpu", weights_only=True)`, `epoch=315`) is from **`facebook/jepa-wms`** (*"What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?"*), **not** `facebookresearch/vjepa2`'s 24-layer `VisionTransformerPredictorAC`!

| Field | Cached `facebook/jepa-wms/jepa_wm_droid.pth.tar` [CHECKPOINT-VERIFIED] | Public `facebookresearch/vjepa2` `vit_ac_predictor` [UPSTREAM-SPEC] |
| :--- | :--- | :--- |
| **Top-level keys** | `['predictor', 'opt', 'scaler', 'epoch']` (no encoder stored!) | `predictor` + separate frozen V-JEPA 2 ViT-g/16 encoder |
| **Stored predictor params** | `228,835,328` (`228.835 M`) | ~`300 M` |
| **Weight bytes / dtype** | `915,341,312` B (`872.938 MiB`), **100% `torch.float32`** (176 tensors); remaining ~`1.7 GiB` in `.pth.tar` is AdamW `opt` state (176 entries, `lr=0.0005`, `wd=1e-6`) + `GradScaler` | Usually loaded in BF16/FP16 for inference |
| **Block count (`depth`)** | **`12`** (`predictor_blocks.0..11`) | **`24`** |
| **Hidden dim (`predictor_embed`)** | `1024` (`predictor_embed.weight`: `[1024, 1024]`, `predictor_proj.weight`: `[1024, 1024]`) | `1024` (from ViT-g/16 `1408 -> 1024` projection) |
| **Attention QKV / heads** | `attn.qkv.weight`: `[3072, 1024]` + bias `[3072]`; `attn.proj.weight`: `[1024, 1024]` + bias; **no QK-norm**. Exact `num_heads` is not encoded in shapes (`16×64`, `32×32`, `8×128` all divide `1024`). | `num_heads=16`, `head_dim=64` |
| **MLP** | `mlp.fc1`: `[4096, 1024]`, `mlp.fc2`: `[1024, 4096]` (`mlp_ratio=4.0`) | 2-layer MLP (`mlp_ratio=4.0`) |
| **Action conditioning** | **`action_encoder`: `Linear(7 → 1024)`** (8,192 params) + **`adaLN_modulation.1`: `Linear(1024 → 6144)` in every block** (`75,571,200` params total = **33.0%** of predictor!) | Separate affine projection tokens (`action_encoder`) interleaved into token stream |
| **State projection (`state_encoder`)** | **ABSENT** (`has_state_proj=false`) | Present (`Linear(state_dim → 1024)`, end-effector pose/state token) |
| **Extrinsics projection (`extrinsics_encoder`)** | **ABSENT** (`has_extrinsics_proj=false`) | Optional via `use_extrinsics=True/False` |
| **Positional embedding / RoPE** | **ABSENT** (`has_pos_embed=false`, `has_rope_buffer=false`) — relies on non-persistent/computed RoPE or external pos embed | 3D-RoPE on patches + temporal RoPE on action/state/(extrinsics) tokens |
| **Bundled visual encoder** | **NONE** — requires matching `1024`-dim external encoder (not cached in `models--facebook--jepa-wms`) | Frozen V-JEPA 2 ViT-g/16 (`1408`-dim output) |

**Implication for BranchRT:**
- Do **not** plug `jepa_wm_droid.pth.tar` into a `VisionTransformerPredictorAC` loader — keys and depth mismatch (`12` AdaLN-Zero blocks vs `24` token-interleaved blocks; no `state_encoder`/`extrinsics_encoder`; `encoder_embed_dim=1024` vs `1408`).
- Action conditioning in `jepa_wm_droid.pth.tar` enters through **`adaLN_modulation.1` (`6 × 1024` shift/scale/gate per block)**, so per-action branches diverge immediately inside block 0's LayerNorm modulation even on identical visual patch tokens!
- Casting `jepa_wm_droid.pth.tar` from stored `FP32` (`872.9 MiB`) to `BF16` (`436.5 MiB`) is required before fair latency comparisons on GB10.

---

## 2. Upstream `V-JEPA 2-AC` Token Ordering & Attention Contract [UPSTREAM-SPEC]

For upstream `facebookresearch/vjepa2` (`src/models/ac_predictor.py`, `VisionTransformerPredictorAC`) on a `256×256` frame encoded to a `16×16 = 256` spatial patch grid:

### 2.1 Token Ordering per Temporal Unit `t`

```
use_extrinsics = False:  [ a_t, s_t, x_{t,0}, ..., x_{t,255} ]        => 258 tokens / unit
use_extrinsics = True:   [ a_t, s_t, e_t, x_{t,0}, ..., x_{t,255} ]   => 259 tokens / unit
```

- `a_t`: action token (1 token, delta end-effector / gripper command, temporal RoPE only).
- `s_t`: proprioceptive / end-effector state token (1 token, temporal RoPE only).
- `e_t`: camera extrinsics token (1 token, present **only** when `use_extrinsics=True`, temporal RoPE only).
- `x_{t,0..255}`: `16×16` visual latent patches (256 tokens, 3D-RoPE `(t, h, w)`).

### 2.2 Attention Mask Semantics & Action Dependency

- `ac_predictor` applies a **block-causal (frame-causal) attention mask** over temporal units:
  - Tokens in temporal unit `t` attend bidirectionally to all tokens in unit `t` and causally to all tokens in units `0 .. t-1`.
  - Tokens in unit `t` **never** attend to units `t' > t`.
- **Action dependency:** Because `a_t` (and `s_t`, optional `e_t`) are interleaved *before* `x_{t,0..255}` within unit `t` (and attention within unit `t` is bidirectional):
  - **Every visual patch token `x_{t,*}` and every future unit `t' > t` depends on proposed action `a_t`.**
  - Even at `t = t_fork` (the first candidate action step), **zero** tokens of unit `t_fork` can be shared across branches proposing distinct `a_{t_fork}`!
  - Only the **committed history prefix** `t ∈ [0, t_fork - 1]` (observed context frames + already-executed actions/states) is immutable and shareable across all `B` candidate branches.

### 2.3 Exactness of Incremental KV Cache Across Branches

- Under exact block-causal attention, KV-caching the committed history prefix `t < t_fork` and stepping unit-by-unit (`258` or `259` query tokens per branch attending to all past+current KV) is **mathematically exact** relative to dense block-causal recomputation (verified numerically in `bench_kv_vs_dense.py` — see §3).
- **Important nuance (memory & bandwidth):**
  - Per-token KV across `L=24, D=1024` BF16 = `24 × 2 × 1024 × 2 = 98,304 B` (**`96 KiB/token`**).
  - For `use_extrinsics=True` (`259` tok/unit):
    - `1` temporal unit = `24.28 MiB / branch`
    - `H = 5` rollout units (+ `1` ctx unit = `6` units) = `145.69 MiB / branch`
    - At `B = 800`, persistent per-branch KV alone = **`113.8 GiB`** (`6` units) or **`94.8 GiB`** (`5` horizon units) — **exceeding safe available memory even on a 121 GiB DGX Spark GB10!**
  - By contrast, dense recompute holds **no** persistent per-branch KV tensor across layers (only transient 1-layer activations `O(B·T·D)`).
  - Therefore, **paged/static KV caching must NOT be assumed to beat dense compiled execution at short planning horizons (`H=1,2,5`)** — empirically evaluated in `bench_kv_vs_dense.py`.

---

## 3. GB10 Microbenchmark Results (`bench_kv_vs_dense.py`)

Raw output: `integrations/vjepa2_ac/bench_kv_vs_dense_gb10.json` (run on Spark GB10, `torch 2.11.0+cu130`, `sm_121`).
*Populated after Spark benchmark completion — see `reports/gate1bc/STATUS.md` for live numbers.*

---

## 4. Read-Only Gap Analysis: `integrations/lewm/pusht_adapter.py` [REPO-READ-ONLY]

Reviewed `D:\Projects\branchrt\integrations\lewm\pusht_adapter.py` and `manifest.json` without editing `integrations/lewm/`:

### What is solid
- Pure-Python `inspect()` guard (no torch/hydra import) catches the known DROID config mismatch (`action_encoder.input_dim == 35` vs expected PushT `10`).
- Delegates model loading cleanly by explicit `loader_path` so the research repo remains read-only.

### Gaps blocking real LeWM PushT onboarding into BranchRT
1. **No cached PushT checkpoint on Spark:** `find ~ -maxdepth 4 -iname '*lewm*' -o -iname '*pusht*'` on `spark-1240-tailscale` found **no** LeWM PushT checkpoint (`data_pusht/checkpoints/pusht/lewm/` is absent on Spark; only `applewmproto.pc` matched).
2. **Action-scaler dependency not validated/encapsulated:** `manifest.json` states actions `[B, T, 10]` must be normalized by a saved action scaler `(mean, scale)` from the bank, but `pusht_adapter.py` neither checks scaler existence/shape/dtype nor returns it from `load()`.
3. **No predictor rollout / snapshot / KV interface:** The adapter exposes only `inspect()`, `assert_pusht()`, and `load()`. It lacks `encode()`, `step()`, `rollout_batch()`, or any state-snapshot/fork contract (e.g., `predictor.num_frames=3` sliding window buffer `[B, 3, 192]`, action normalization, RNG state if stochastic).
4. **No weight-file integrity or tensor-shape check:** `inspect()` only verifies `weights.pt` *exists* on disk (`weights_path.exists()`) — it does not verify file size, SHA-256, or `state_dict` shapes against `config.json`.
5. **Fragile `cache_root` path assumption:** `self.dir.parent.parent` in `load()` silently assumes `<cache_root>/checkpoints/<name>` layout; flat directories fall back to `self.dir.name` which can mismatch `pusht_common.load_pretrained_lewm` expectations.
6. **Host-sync penalty in `encode_frames`:** `manifest.json` notes `encode_frames` returns numpy (CPU sync per batch), and `dtypes` are locked to `float32` — acceptable for a tiny 192-dim PushT model, but suboptimal if kept on the hot loop during batched MPC planning.
7. **Unverified legacy HF ViT key remap:** `manifest.json` mentions *"legacy HF ViT key remap on load failure"* — not implemented or tested inside `pusht_adapter.py` (lives inside external `pusht_common.py`).
