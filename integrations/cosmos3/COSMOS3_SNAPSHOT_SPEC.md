# Cosmos3-Nano Exact Multi-Branch Snapshot & Fork Specification (`Gate 1C`)

**Date:** 2026-12-28
**Target checkpoint (already cached on DGX Spark):**
- `~/.cache/huggingface/hub/models--nvidia--Cosmos3-Nano/snapshots/45666784803b3a7ad577e0def405f9afcc3bddb2` (`refs/main`)
  *(Note: sibling snapshots `411f42a8...` and `e59a53c2...` point to identical config blobs.)*
- **Runtime framework inspected:** `~/miniconda3/envs/cosmos_wam/bin/python` (`torch 2.9.0+cu130`, `diffusers 0.39.0`, `transformers 4.57.1`, `safetensors 0.8.0`, `flash_attn 2.7.4.post1`, `natten 0.21.0`).
  *(Note: `torch 2.9.0+cu130` emits a CUDA capability warning for GB10 `sm_121` vs `(8.0)-(12.0)`, though BF16 CUDA ops execute.)*

> **Safety & honesty note:** Full 36-layer `Cosmos3-Nano` transformer runtime loading (`28.26 GiB` BF16 weights alone, `30,347,338,240` B tensor bytes across 7 safetensors shards) is **deferred/pending** per Spark unified-memory safety policy. Every config/shape/byte number below is tagged **[CONFIG/HEADER-VERIFIED]** (`inspect_cosmos3_nano.py`), **[DIFFUSERS-0.39-SOURCE]**, or **[PROBE-MEASURED]** (`snapshot_probe.py` on GB10).

---

## 1. Model Component Footprint [CONFIG/HEADER-VERIFIED]

| Component | Class | Params | Dtype | File Size | Notes |
| :--- | :--- | ---: | :--- | ---: | :--- |
| `transformer/` | `Cosmos3OmniTransformer` | `15.17 B` | **BF16** (814 tensors; keep `time_embedder` **FP32** at runtime!) | `28.263 GiB` (7 shards) | Dual-pathway MoT (`layers.0..35`), `embed_tokens` + `lm_head` `[151936, 4096]` (`1.245 GB` each) |
| `vae/` | `AutoencoderKLWan` | `0.7047 B` | **BF16** (196 tensors) | `1.3126 GiB` | Derived from `Wan-AI/Wan2.2-TI2V-5B-Diffusers`, `z_dim=48`, spatial `16×`, temporal `4×`, `patch_size=2` |
| `vision_encoder/` | `Qwen3VLVisionModel` | `0.5764 B` | **BF16** (351 tensors) | `1.0736 GiB` | `depth=27`, `hidden=1152`, `out_hidden=4096`, `patch=16`, `spatial_merge=2`, `temporal_patch=2` |
| `sound_tokenizer/` | `Cosmos3AVAEAudioTokenizer` | `0.4963 B` | **F32** (249 tensors) | `1.8488 GiB` | 48 kHz stereo non-causal VAE (`causal: false`), 25 Hz 64-ch latents |
| `scheduler/` | `UniPCMultistepScheduler` | — | config | — | `prediction_type=flow_prediction`, `solver_order=2`, `solver_type=bh2`, `use_flow_sigmas=true`, `use_karras_sigmas=true`, `sigma_min=0.147`, `sigma_max=200.0` |
| **Total safetensors** | — | `16.95 B` | BF16 + F32 | **`32.498 GiB`** | Weights only (excludes activations, KV pools, 3× schedulers, PyTorch/CUDA context) |

**Bonus cached sibling noted (metadata only):**
- `models--nvidia--Cosmos3-Edge-Policy-DROID` (`a7c7288f...`): **`8.5421 GiB`** total, `Cosmos3OmniTransformer` with `num_hidden_layers=28`, `hidden_size=2048`, `num_attention_heads=16`, `num_key_value_heads=8`, `head_dim=128`, `action_dim=64`, `action_gen=true`. (Prime smaller real checkpoint for a future full-weight runtime test on GB10!)
- `models--nvidia--Cosmos-Policy-ALOHA-Predict2-2B` (`68e3f927...`): `3.6443 GiB` single `.pt` file.
- `models--nvidia--Cosmos-Predict2.5-2B` (`85f8ae7b...`): `0.5685 GiB` (`tokenizer.pth` + empty text embeddings only — **incomplete**, no DiT weights cached).
- `models--Wan-AI--Wan2.2-TI2V-5B` (`921dbaf3...`): `2.6252 GiB` (`Wan2.2_VAE.pth` only — **incomplete**).

### Critical Runtime Dtype Catch [DIFFUSERS-0.39-SOURCE / PROBE]
- `Cosmos3OmniTransformer` marks `time_embedder` as a **keep-in-float32** module (`self.time_proj` emits FP32, so naively calling `.to(dtype=torch.bfloat16)` crashes `F.linear` with `Float` vs `BFloat16`!). Always keep `time_embedder` in FP32 (`from_pretrained(..., torch_dtype=torch.bfloat16)` handles this automatically).

---

## 2. Exact Architecture & Crucial `diffusers 0.39.0` Findings [CONFIG + SOURCE]

From `transformer/config.json` and `diffusers/models/transformers/transformer_cosmos3.py`:
- **`joint_attn_implementation = "two_way"`**: Confirmed by both weight keys and `Cosmos3AttnProcessor` (`L29–99`).
  - **UND pathway** (understanding / text prefix `[0 : und_len]`): `to_q/to_k/to_v` (`[4096,4096]` / `[1024,4096]` / `[1024,4096]`), `norm_q/norm_k` (`[128]`), `to_out`, `mlp` (SwiGLU `4096↔12288`). Runs `dispatch_attention_fn(q_und, k_und, v_und, is_causal=True, enable_gqa=True)` — **strictly causal self-attention over UND only; NEVER attends to GEN.**
  - **GEN pathway** (video + optional sound + optional action `[und_len : seq_len]`): `add_q_proj/add_k_proj/add_v_proj`, `norm_added_q/norm_added_k`, `to_add_out`, `mlp_moe_gen` (SwiGLU `4096↔12288`). Runs `dispatch_attention_fn(q_gen, cat([k_und, k_gen]), cat([v_und, v_gen]), is_causal=False, enable_gqa=True)` — **full bidirectional attention over all `und + gen` tokens.**
- **`use_moe = true`**: Here this means **dual-pathway Mixture-of-Transformers** (1 `mlp` for UND + 1 `mlp_moe_gen` for GEN per layer = 2 dense SwiGLU FFNs), **not** sparse routed experts!
- **`use_cache = true` vs reality**: `transformer/config.json` sets `"use_cache": true` (inherited from `qwen3_vl_text`), **but `Cosmos3OmniTransformer.forward()` in `diffusers 0.39.0` accepts NO `past_key_values` argument!** BranchRT must patch/wrap `Cosmos3AttnProcessor` and `Cosmos3VLTextMoTDecoderLayer` to cache UND KV (and optional chunk-causal GEN KV).
- **`video_temporal_causal = false`**: Base `Cosmos3-Nano` is **bidirectional across all video frames inside a forward pass**, *not* natively chunk-causal autoregressive! True committed-clean GEN KV caching across chunks requires either (a) attention-mask modification + chunk-causal post-training, or (b) re-encoding committed clean frames as `t=0` conditioning tokens inside `gen_seq` on each rollout window (exact for base weights, higher FLOPs).

---

## 3. Complete Branch Snapshot State Checklist (Chunk-Boundary Fork)

To snapshot and fork a running multi-branch rollout cleanly at a committed chunk boundary (producing bitwise-identical sibling continuations when actions/noise match, and zero cross-branch aliasing when they diverge), **all 8 state components below** must be captured/isolated:

### (1) Encode-Once UND KV Cache — **Immutable & Shared Across Branches** [CONFIG/HEADER-VERIFIED]
- Source: `to_k`, `to_v` (+ `norm_k` + `unified_3d_mrope` rotation!) for `und_seq` (`[0 : und_len]`).
- Per-layer K and V shape: `[T_und, 8, 128]` (BF16; `H_kv=8`, `H_q=32`, GQA ratio `4`, `head_dim=128`).
- **Exact bytes:**
  - Per token per layer (K+V): `2 × 8 × 128 × 2 B = 4,096 B` (`4 KiB`).
  - Per token across all `36` layers: `36 × 4,096 B = 147,456 B` (**`144 KiB/token`**, or **`144.0 MiB` per `1,024` tokens**).
- CFG note: `Cosmos3OmniPipeline` runs **two** separate prompts (`cond` vs `uncond`) when `guidance_scale > 1.0`. Cache **both** UND KVs separately (`2 × T_und × 144 KiB`), still `O(1)` across all `B` branches!
- **Savings:** Eliminates `to_q/k/v/out` + `mlp` (50% of 36-layer linear weights = ~14.1 GiB read traffic per denoising step!) on steps `2..35`.

### (2) Committed Clean GEN KV Cache — **Tree-Shareable Across Siblings** *(requires causal-chunk patch / post-training)* [CONFIG/HEADER-VERIFIED]
- Per-layer K and V shape: `[T_clean_gen, 8, 128]` (BF16) from `add_k_proj`/`add_v_proj` + `norm_added_k` + RoPE.
- Same **`144 KiB/token`** across all 36 layers!
- Exact visual latent token grid (`VAE spatial 16×` × `transformer latent_patch_size 2` = **`32×` total spatial downsample**; `VAE temporal 4×` after frame 0):

| Resolution | Patch Grid `(H_p × W_p)` | Tokens / Latent Frame | 1 Lat Frame KV | 4 Lat Frames (13 px) | 9 Lat Frames (33 px) | 24 Lat Frames (93 px) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `256 × 256` | `8 × 8` | `64` | `9.000 MiB` | `36.000 MiB` | `81.000 MiB` | `216.000 MiB` |
| `480 × 832` | `15 × 26` | `390` | `54.844 MiB` | `219.375 MiB` | `493.594 MiB` | `1,316.250 MiB` |
| `704 × 1280` | `22 × 40` | `880` | `123.750 MiB` | `495.000 MiB` | `1,113.750 MiB` | `2,970.000 MiB` |

*(Plus optional action tokens: `1` tok/action-step = `144 KiB/step`; sound tokens: `25` tok/s = `3.52 MiB/s`.)*
- **Note:** Only clean committed frames (with `timestep = 0`) belong here. Under base `Cosmos3-Nano` (`video_temporal_causal=false`), this cache is **not** exact without causal-mask fine-tuning.

### (3) Active Noisy Chunk Scratch Buffer — **Per-Branch, NOT Shareable Mid-Chunk**
- Inside an active denoising chunk (`vision_noisy_frame_indexes`, optional `sound_noisy_frame_indexes`, optional `action_noisy_frame_indexes`), attention is fully bidirectional and every token's representation changes across denoising steps and proposed actions.
- Must be allocated **per branch** (`[B_local, C=48, T_chunk, H/16, W/16]` pre-patchify latent; `[T_chunk * H_p * W_p, 4096]` hidden scratch during forward).
- E.g., `480×832`, 4-latent-frame chunk: latent `[48, 4, 30, 52]` = `299,520` elems (`585 KiB` BF16 / `1.14 MiB` FP32).

### (4) `unified_3d_mrope` Position IDs & RoPE Precision State [CONFIG + SOURCE]
- `position_ids` shape: **`[3, sequence_length]`** (`(t, h, w)` axes), computed per segment via `get_3d_mrope_ids_text_tokens` / `get_3d_mrope_ids_vae_tokens` (`pipeline_cosmos3_omni.py:60–128`).
- `rope_scaling`: `mrope_interleaved: true`, `mrope_section: [24, 20, 20]` (sum = `64 = head_dim // 2`), `rope_theta: 5,000,000`, `unified_3d_mrope_reset_spatial_ids: true`, `unified_3d_mrope_temporal_modality_margin: 15000`.
- **Snapshot requirement:** Must save the monotonic `temporal_offset` / `start_frame_offset` scalar(s) plus `fps` (because `enable_fps_modulation=true` scales `t_index` as `float32`: `(frame_indices + start_frame_offset) / tps * base_tps + temporal_offset`!).
- **Precision rule:** `Cosmos3VLTextRotaryEmbedding.forward()` explicitly disables autocast so `inv_freq @ position_ids` runs in **FP32**, because BF16 collapses consecutive integers past `256` (verified in `snapshot_probe.py`).

### (5) Philox / PyTorch CUDA RNG State
- Snapshot `torch.cuda.get_rng_state(device)` (exact byte count measured in `snapshot_probe.py` — typically 16 B Philox `(seed, offset)` in PyTorch CUDA generator!).
- On fork: either restore identical snapshot state (deterministic replay / CRN — common random numbers across branches!) or assign deterministic child-derived `(seed, offset)` per branch ID to prevent correlation bugs.

### (6) `UniPCMultistepScheduler` State (×3 Independent Instances!) [DIFFUSERS-0.39-SOURCE]
From `pipeline_cosmos3_omni.py:1607–1612`:
> `sound_scheduler = copy.deepcopy(self.scheduler)`
> `action_scheduler = copy.deepcopy(self.scheduler)`

When video + sound + action are active, **3 separate scheduler instances** carry mutable per-step state:
- `model_outputs`: `list[Tensor | None]` of length `solver_order = 2` (2× modal latent size)
- `timestep_list`: `list[int | float | Tensor | None]` of length `2`
- `last_sample`: `Tensor | None` (1× modal latent size)
- `lower_order_nums`: `int`
- `this_order`: `int` (assigned inside `step()`)
- `_step_index`: `int | None`
- `_begin_index`: `int | None`
- `timesteps`, `sigmas` (1D schedule vectors), `num_inference_steps`
- **At a clean chunk boundary:** reset all 3 schedulers (`set_timesteps(...)`, `_step_index=None`, `lower_order_nums=0`, `model_outputs=[None, None]`, `last_sample=None`).
- **At a mid-denoise fork (step `k`):** clone ALL buffers above (approx. `3×` modal latent bytes for `model_outputs[0..1]` + `last_sample` per scheduler — e.g., at `480×832`, 4 lat frames FP32, `3 × 1.14 MiB ≈ 3.43 MiB` vision scheduler state!). Exact measured bytes in `cosmos3_snapshot_probe_gb10.json`.

### (7) `AutoencoderKLWan` Causal-Conv Cache State [DIFFUSERS-0.39-SOURCE]
- From `autoencoder_kl_wan.py` (`meta` enumeration of `Cosmos3-Nano/vae/config.json`):
  - **Encoder:** `26` `WanCausalConv3d` modules (`_enc_feat_map` list of 26 slots; `2` `1×1×1` shortcuts, `2` `time_conv` with `downsample3d` storing `x[:, :, -1:, :, :]`, remaining `3×3×3` convs storing `CACHE_T=2` trailing frames!).
  - **Decoder:** `34` `WanCausalConv3d` modules (`_feat_map` list of 34 slots; `2` `1×1×1` shortcuts, `2` `upsample3d` `time_conv` storing either sentinel string **`"Rep"`** on chunk 0 or `CACHE_T=2` tensor thereafter!).
- **Critical trap:** `_feat_map` mixes **`None`**, the string sentinel **`"Rep"`**, and `torch.Tensor` entries — BranchRT's snapshot serializer **must preserve `"Rep"` vs `None`!** Also note `AutoencoderKLWan._encode()` / `_decode()` call `self.clear_cache()` automatically, so streaming chunk-by-chunk across a fork requires calling `vae.encoder(..., feat_cache=branch_cache, feat_idx=[0])` / `vae.decoder(...)` directly (as proven in `snapshot_probe.py`)!
- *(Note: `Cosmos3AVAEAudioTokenizer` has `causal: false` in `sound_tokenizer/config.json`, so audio tokenizer has **no** causal streaming conv cache — only stateless segment windows.)*

### (8) Action, FPS & Embodiment Domain Conditioning State
- `action_dim = 64` (padded from `raw_action_dim`; pipeline zeroes `action_latents[:, raw_action_dim_resolved:] = 0` after every step — `pipeline_cosmos3_omni.py:1751–1752`!).
- `action_gen = true`: actions can be **conditioned** (forward dynamics: clean `action_condition_mask=True`, not in `action_mse_loss_indexes`) or **denoised** (policy / inverse dynamics).
- `num_embodiment_domains = 32`: `action_proj_in` and `action_proj_out` are `DomainAwareLinear` (`[32, 262144]` BF16 weights + `[32, 4096]` / `[32, 64]` biases) indexed by `action_domain_ids`. Must snapshot `domain_id`, `raw_action_dim_resolved`, `action_condition_mask`, and `fps` per branch!

---

## 4. Measured Snapshot Probe & Deferred Full-36L Memory Budget [PROBE-MEASURED]

Raw probe output: [cosmos3_snapshot_probe_gb10.json](file:///D:/Projects/branchrt/integrations/cosmos3/cosmos3_snapshot_probe_gb10.json) (log: [cosmos3_snapshot_probe.log](file:///D:/Projects/branchrt/reports/gate1bc/logs/cosmos3_snapshot_probe.log)), executed on DGX Spark GB10 (`NVIDIA GB10`, `sm_121`, `torch 2.9.0+cu130`, `diffusers 0.39.0`, `MemAvailable: 109.09 GiB → 107.40 GiB`).

### 4.1 Probe Results Summary

| Probe | Exact Measured State / Bytes | Verification Result |
| :--- | :--- | :--- |
| **CUDA Philox RNG fork** | `torch.cuda.get_rng_state()`: `[16]` `uint8` (**`16 B`**) | Step 1 & 2 **bitwise equal** (`sha256` match `17b695cdea1fd7e6`); diverged branch `858b5f2e7eeec4e4` |
| **3× `UniPCMultistepScheduler` fork** (`step_index=2`, `solver_order=2`, `bh2`) | Vision `[1,48,4,30,52]` FP32: **`3,594,352 B`** (`3.428 MiB`)<br>Sound `[1,25,64]` FP32: **`19,312 B`**<br>Action `[1,16,64]` FP32: **`12,400 B`**<br>Total: **`3,626,064 B` (`3.4581 MiB`)** | Vision, sound, action continuations **all bitwise equal**; perturbed velocity diverged (`0.011725` vis, `0.023449` act); parent snapshot unmodified |
| **1-layer `Cosmos3OmniTransformer` UND KV + `mrope`** (exact Nano dims, `3.139 GiB` BF16 incl. `embed_tokens`+`lm_head`) | `k_und`: `[32, 8, 128]` BF16 = **`4,096 B/tok/layer`** (36L extrapolated: **`147,456 B = 144 KiB/tok`**, exact match to §3.1) | Cached-UND-KV vs full `Cosmos3OmniTransformer.forward()` **`max_abs_diff = 0.0`**; repeat **bitwise equal**; action perturbation changed vision pred (`0.03125`); BF16 collapsed `14` integers `[256..269]` into only **`7` distinct values** (confirms FP32 RoPE requirement!) |
| **Real cached `AutoencoderKLWan` encode cache** (`1.313 GiB` BF16 weights) | `256×256`: `24/26` tensor slots, **`73.562 MiB`** (`77,135,872 B`)<br>`480×832`: `24/26` tensor slots, **`448.271 MiB`** (`470,046,720 B`) | Branch A vs B restore **bitwise equal** at both resolutions |
| **Real cached `AutoencoderKLWan` decode cache** (`1.313 GiB` BF16 weights) | `256×256`: `32/34` tensor slots, **`223.047 MiB`** (`233,881,600 B`)<br>`480×832`: `32/34` tensor slots, **`1,359.192 MiB` (`1.327 GiB`!)** (`1,425,216,000 B`) | Branch A vs B restore **bitwise equal** at both resolutions; **peak VAE alloc = `16.5854 GiB`** (untiled `480×832`!) |

> **Major practical discovery:** At `480×832`, a single branch's streaming `AutoencoderKLWan` **decoder** cache (`1.327 GiB`) is **6.2× larger** than a 4-latent-frame KV cache (`219.4 MiB`), and untiled VAE execution peaked at **`16.59 GiB`**! Always (a) score candidate MPC branches in **latent space** (never decode rejected branches), and (b) enable spatial tiling / lazy decoder cache allocation for visualization.

### 4.2 Deferred Full 36-Layer `Cosmos3-Nano` Memory Budget (Unified Memory, GB10 = `121 GiB` Total / `~109 GiB` Avail)

**Status:** **DEFERRED / PENDING** (not loaded in full during Gate 1C per safety policy).

| Component | Single Stream (`B=1`, `480×832`, 4 lat frames) | `B=8` Branches (latent MPC, decode winner only) | Basis |
| :--- | ---: | ---: | :--- |
| `transformer` BF16 weights (36L, `time_embedder` FP32) | `28.26 GiB` | `28.26 GiB` | Header-verified (`30.35 GB` tensor bytes) |
| `vae` BF16 weights | `1.31 GiB` | `1.31 GiB` | Header-verified |
| `vision_encoder` BF16 weights *(can offload after encode!)* | `1.07 GiB` | `1.07 GiB` (or `0 GiB`) | Header-verified |
| `sound_tokenizer` F32 weights *(optional)* | `1.85 GiB` | `1.85 GiB` (or `0 GiB`) | Header-verified |
| UND KV (`cond` + `uncond`, e.g., `512` tok each) | `0.14 GiB` | `0.14 GiB` (shared `O(1)`!) | Config-derived (`144 KiB/tok`) |
| Committed clean GEN KV *(hypothetical causal, 4 lat = `1,560` tok)* | `0.21 GiB` | `0.21 GiB` shared + `1.71 GiB` / child chunk | Config-derived (`144 KiB/tok`) |
| 3× `UniPC` schedulers (FP32, 4 lat chunk) | `0.003 GiB` | `0.027 GiB` | Probe-measured (`3.46 MiB/branch`) |
| CUDA Philox RNG state | `16 B` | `128 B` | Probe-measured |
| `AutoencoderKLWan` decode cache (winner only vs all `B`) | `1.33 GiB` | `1.33 GiB` (winner) vs `10.62 GiB` (all 8) | Probe-measured (`1.327 GiB/branch`) |
| Untiled VAE decode scratch peak (at `480×832`) | ~`15.2 GiB` above weights | ~`15.2 GiB` (sequential winner) | Probe-measured (`16.59 GiB` total) |
| DiT transient activations (estimate, CFG=2) | ~`2–6 GiB` | ~`8–20 GiB` *(estimated, unmeasured)* | Analytical estimate |
| **Estimated Peak Total (latent MPC, winner-only tiled VAE)** | **~`36–40 GiB`** | **~`44–58 GiB`** | Feasible only with headroom + no competing jobs; **FP8/INT8 quantization drops transformer to ~`14 GiB`**, recommended before multi-branch live load! |

> **Recommended next real-weight step:** Run full-weight multi-branch onboarding first on the already-cached **`models--nvidia--Cosmos3-Edge-Policy-DROID`** (`8.54 GiB` total, 28-layer `Cosmos3OmniTransformer`, `hidden=2048`, `action_dim=64`), then quantize or load `Cosmos3-Nano` (`28.26 GiB`) in an isolated window.

---

## 5. Stage 1C Runtime Addendum — Cosmos3-Edge Real Checkpoint (`2026-12-29`)

The original Stage 1C runtime analysis above was performed against the older diffusers `0.39.x` lineage. A later real-checkpoint probe of `Cosmos3-Edge-Policy-DROID` showed that this stale runtime is the root cause of the partial state-dict coverage: `549` checkpoint keys vs `628` model keys, `516` overlapping keys, `112` meta tensors materialized, and `semantic_checkpoint_validation_complete = false` (`reports/stage1c/gb10_cosmos3_real_probe.json`).

Using a non-mutating diffusers `0.44.0` overlay (`integrations/cosmos3/install_diffusers044_overlay.sh`, exact 42-package lock in `requirements-diffusers044-overlay.txt`), the same Edge checkpoint now loads with exact coverage on DGX Spark (`reports/stage1c/gb10_cosmos3_real_probe_diffusers044_overlay.json`):

- Python `3.11.15`, torch `2.11.0+cu130`, diffusers `0.44.0`, transformers `5.27.1`, huggingface-hub `2.8.0`;
- `28/28` configured layers patched;
- checkpoint/model keys `549/549`, overlap `549`, checkpoint-only `0`, model-only `0`;
- meta tensors materialized `0`;
- `semantic_checkpoint_validation_complete = true`;
- Edge expected BF16 UND KV cost: `114,688 B/token` (28 layers), distinct from the 36-layer Nano reference `147,456 B/token`.

This closes the Stage 1C checkpoint-loading/version-compatibility gap. It does not change the earlier memory/decode-cache measurements, does not execute a full 36-layer Nano runtime load, and does not constitute an end-to-end generation-quality benchmark. Warnings about `backbone_type` and `temporal_compression_factor` remain expected because those are Omni pipeline/mRoPE configuration fields rather than `Cosmos3OmniTransformer` constructor fields in upstream diffusers `0.44.0`.
