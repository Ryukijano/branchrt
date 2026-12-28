# 4-Track HF CUDA Kernel Upstream Audit (2026-12-28)

**Auditor:** Helper 4 (Independent Verification & Upstream Kernel Audit)  
**Policy:** Audit existing production-grade upstream libraries (CUTLASS, FlashInfer, Triton, HF Kernel Hub, cuEquivariance, CCCL, Transformer Engine, PyPose/LieTorch/gsplat/nvdiffrast/Warp, PyTorch built-ins) *before* writing any new BranchRT CUDA/Triton/HF-Kernel-Hub kernels. Every URL below was confirmed via live web search on 2026-12-28; no speculative or unverified links are included.

**Classification Key:**
- **USE_UPSTREAM** — Upstream library already solves the primitive cleanly and competitively; do NOT reimplement.
- **WRAP_OR_EXTEND** — Upstream covers the core math or single-layer op, but BranchRT needs a thin adapter, multi-layer pointer-table wrapper, deterministic tie-breaking, or HF Kernel Hub (`build.toml` / `tvm-ffi`) packaging around it.
- **BUILD_NOVEL_BRANCHRT** — No upstream primitive matches BranchRT's exact branching/state/multi-layer/zero-copy semantics (must still pass Gate-0 `nsys`/`ncu` + fair `torch.compile` baseline before claiming novelty!).

> [!IMPORTANT]
> **Critical Gate-0 Rule:** Even for `BUILD_NOVEL_BRANCHRT` candidates, our independent audit of `reports/crossarch/` showed that TorchInductor (`torch.compile`) already reaches **~673–751 GB/s** (78–87% of L40S 864 GB/s peak) on dense elementwise/reduction kernels. Never write a custom kernel unless Gate-0 profiling proves either (a) launch/multi-layer pointer-table overhead dominates, (b) transient allocation/VRAM spikes break feasibility, (c) cross-layer/fused semantics prevent Inductor fusion, or (d) deterministic/exact-numerical contracts are violated by upstream.

---

## Verified Upstream Ecosystem Inventory

| Library | Verified URL | Primary Strength |
|---|---|---|
| Hugging Face Kernels / Hub | https://github.com/huggingface/kernels | Dynamic `get_kernel()`, Nix-based `kernel-builder`, ABI isolation |
| HF `kernels-community` | https://github.com/huggingface/kernels-community | Community prebuilt CUDA/Triton kernels for `transformers`/`diffusers` |
| NVIDIA CUTLASS / CuTe | https://github.com/NVIDIA/cutlass | Tensor Core GEMMs, block-scaled MXFP8/MXFP4, grouped GEMMs, CuTe DSL |
| FlashInfer | https://github.com/flashinfer-ai/flashinfer · https://docs.flashinfer.ai/modules/page.html | Paged KV append, fused RoPE+quant+append (FP8/NVFP4), attention |
| NVIDIA CCCL (CUB/Thrust) | https://github.com/NVIDIA/cccl | `cub::DeviceSegmentedTopK`, `DeviceBatchedTopK`, deterministic `DeviceReduce` |
| NVIDIA Transformer Engine | https://github.com/NVIDIA/TransformerEngine | FP8/NVFP4/MX recipes, fused LayerNorm/RMSNorm/attention/GEMMs |
| NVIDIA cuEquivariance | https://github.com/NVIDIA/cuEquivariance | SE(3)/O(3) tensor products, triangle attention/multiplicative updates |
| NVIDIA Warp | https://github.com/NVIDIA/warp | JIT CUDA kernels for robotics, spatial BVH/hash grids, geometry |
| Dao-AILab FlashAttention | https://github.com/Dao-AILab/flash-attention | FA2/FA3 exact IO-aware attention |
| OpenAI Triton | https://github.com/triton-lang/triton | Python-authored fused elementwise, norm, quantization, RoPE kernels |
| LinkedIn Liger-Kernel | https://github.com/linkedin/Liger-Kernel | Fused Triton RMSNorm, RoPE, SwiGLU, CrossEntropy |
| SGLang / `sgl-kernel` | https://github.com/sgl-project/sglang · https://github.com/sgl-project/sgl-kernel | AOT CUDA serving kernels (FP8 quant, RMSNorm, activations) |
| vLLM | https://github.com/vllm-project/vllm | `rotary_embedding` (`pos_encoding_kernels.cu`), `quant_kv_cache`, paged KV |
| PyTorch AO (`torchao`) | https://github.com/pytorch/ao | Native INT8/FP8/INT4 quantization & sparsity |
| xDiT (`xfuser`) | https://github.com/xdit-project/xDiT | DiT sequence/CFG/PipeFusion parallelism |
| Cache-DiT | https://github.com/vipshop/cache-dit | Runtime DiT residual caching (DBCache, TaylorSeer, TeaCache-style) |
| Nunchaku (SVDQuant) | https://github.com/nunchux-ai/nunchaku | Low-bit (4-bit) DiT inference & outlier absorption *(moved from `mit-han-lab/nunchaku`)* |
| Kornia | https://github.com/kornia/kornia | Differentiable `SE(3)`/`SO(3)` geometry & `DepthWarper` |
| PyPose | https://github.com/pypose/pypose | Batched `LieTensor` (`SO(3)`/`SE(3)`/`Sim(3)`) CUDA ops |
| LieTorch | https://github.com/princeton-vl/lietorch | Tangent-space `SE(3)`/`SO(3)` CUDA extensions |
| PyTorch3D | https://github.com/facebookresearch/pytorch3d | Batched 3D transforms, point clouds, rasterization |
| `gsplat` | https://github.com/nerfstudio-project/gsplat | CUDA 3D Gaussian splatting & depth rendering |
| `nvdiffrast` | https://github.com/NVlabs/nvdiffrast | Low-level CUDA rasterization/interpolation primitives |

*(Note: `vllm-project/vllm-omni` RFC `#4497` — World Models Memory Semantics under `#1987`, over `#4480` + `#4366` — is an architectural runtime spec, not a reusable CUDA kernel package.)*

---

## Track 1: World-Model Kernels

| Candidate Primitive | Classification | Upstream Evidence & Gap Analysis | Recommended Action |
|---|---|---|---|
| **Standard 1D RoPE + Paged KV append (BF16/FP16/FP8/NVFP4)** | **USE_UPSTREAM** | `flashinfer.page` already provides `append_paged_kv_cache`, `nvfp4_quantize_append_paged_kv_cache_with_slot_mapping`, `fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping`, and `append_paged_mla_kv_cache`; `vllm` has `pos_encoding_kernels.cu`; `Liger-Kernel` has fused Triton RoPE. | Do NOT rebuild 1D LLM RoPE+paged-append. Use FlashInfer directly whenever standard paged KV layouts match. |
| **Fused 4D Axial RoPE + Pre-Rotated Ring-KV Append (multi-layer ptr-table)** | **WRAP_OR_EXTEND** *(→ BUILD only after fixing scalar/div-mod bottlenecks)* | Upstream RoPE kernels (`FlashInfer`, `vLLM`, `Liger-Kernel`) target 1D/M-RoPE text tokens and paged LLM block tables, **not** 4D spatial-temporal axial RoPE `(t, y, x, ...)` writing directly into multi-layer `[B, Hkv, T_cache, S, D]` ring slots via a single pointer-table launch with `-1` sentinel skip and FP32 trig tables. However, BranchRT's current `axial_rope_kv.cu` is scalar (2-elem) with 64-bit div/mod and stalled at ~`701 GB/s` on H200 (14.6% of 4.8 TB/s!). | Vectorize (`uint4`/8×fp16) + eliminate 64-bit div/mod + pre-allocate ptr tables outside timed loop; compare against **Triton** and **`torch.compile`** before packaging for HF Kernel Hub. Check `kernels-community` / `diffusers` 3D RoPE first for single-layer reuse. |
| **Single-layer KV gather/scatter (copy/index)** | **USE_UPSTREAM** | On H200/L40S, pure-Python ring slot indexing already cut `kv_update` `94.0 → 12.0 ms/step` in Gate-0; single-layer `torch.index_copy_` / slice `copy_` hits `607–670 GB/s` on L40S (70–78% peak). | Do NOT ship standalone identity single-slot gather/scatter. |
| **Multi-layer pointer-table KV gather/scatter + `quant_i8_sym` + disjointness validator** | **BUILD_NOVEL_BRANCHRT** | No upstream library fuses: (a) `L`-layer heterogeneous pointer-table dispatch in 1 launch, (b) sentinel `-1` skip + device-side alias/dup-dst/OOB validation (`ERR_NEG_INDEX|ERR_OOB_INDEX|ERR_DUP_DST|ERR_ALIAS_RW`), and (c) symmetric group-wise `int8` pack/unpack directly across branching slots (`ctx=2` prefix broadcast + CoW scatter). Note: FlashInfer's `per_token_group_quant_8bit` covers dense single-tensor FP8/8-bit quant without branching pointer-tables or validators; on L40S `torch.compile` loop matched K1 at `0.998×` (`707.8` vs `706.5 GB/s`). | Keep K1 strictly for **multi-layer branching/validation/zero-copy semantics** — AND re-benchmark `quant_i8_sym` on H200 (currently `665–684 GB/s`, only 14% of 4.8 TB/s!) against working `torch.compile` + `flashinfer.quantization`. |
| **Trajectory-risk reduction (`K2 Mode A`: latent goal L1/L2/Cosine)** | **WRAP_OR_EXTEND** *(defer custom CUDA until fair fp16 `torch.compile` re-benchmark!)* | Audit found `traj-risk-rs/verify_spark.py` compared K2 (`fp16` input, `2.556 GB`) against `torch.compile` (`fp32` `zf`, `5.112 GB`), which ran at **`750.8 GB/s` > BranchRT's `674.4 GB/s`** on L40S! And on H200, scalar `traj_risk_reduce.cu` hit only `1,006.6 GB/s` (21% of 4.8 TB/s). Dense fp16→fp32 fused reduction is textbook **Triton / `torch.compile`** territory (`max` ~2% of 22M step time; VRAM spike is solvable by chunking or Triton/Inductor fusion). | Re-run fair `fp16`-input `torch.compile` AND a 25-line Triton kernel first. Build custom `cutile-rs`/CUDA only if **valid-length masked NaN isolation + multi-metric streaming** fails to fuse cleanly in Inductor/Triton. |
| **Segmented / Batched Top-K (`K3`: ragged CSR + deterministic tie-break)** | **USE_UPSTREAM** *(when CUDA ≥ 13.2 / CCCL ≥ 3.3)* / **WRAP_OR_EXTEND** *(for determinism)* | NVIDIA CCCL 3.3+ ships `cub::DeviceSegmentedTopK` and `cub::DeviceBatchedTopK` specifically for multi-segment routing (MoE, sparse attention). On Spark, CCCL was `13.0.85` (pre-3.3.0), while Calder already has CUDA `13.3.0`! Uniform `torch.topk` took `23 µs` (`<0.001%` of CEM iter); padded `torch.topk` hit `0.034–0.174 ms`. | Wait for/use **CCCL 3.3+ `cub::DeviceSegmentedTopK`** on Calder/newer Spark. Wrap only if lowest-index deterministic tie-breaking is proven absent and `S ≥ 1024` ragged batching becomes a real bottleneck. |
| **Branch compaction & latent-history ring updates** | **BUILD_NOVEL_BRANCHRT** *(narrow; Gate-0 first)* | Pruning dead rollouts + compacting surviving active KV rings + remapping block tables in-place (zero host sync, arena-ledger consistent) is specific to branching world-model planning (no LLM serving stack does fixed-horizon CEM population compaction over 4D/5D latent histories). `vllm-omni` RFC `#4497` discusses session-level WMMS semantics conceptually, not a compaction kernel. | Only build after profiling shows real compaction time > 5% of rollout step on target checkpoints (e.g., RoboJEPA-1B / Cosmos / LingBot-World). |

---

## Track 2: Diffusion Kernels

| Candidate Primitive | Classification | Upstream Evidence & Gap Analysis | Recommended Action |
|---|---|---|---|
| **Fused AdaLN / RMSNorm / conditioning modulation (`scale`/`shift`/`gate`)** | **USE_UPSTREAM** / **WRAP_OR_EXTEND** | `NVIDIA/TransformerEngine` (fused LayerNorm/RMSNorm), `linkedin/Liger-Kernel` (Triton RMSNorm), `sgl-project/sgl-kernel`, and `huggingface/kernels-community` (via `diffusers` dynamic kernels) already cover dense normalization + modulation; `torch.compile` fuses affine `scale`/`shift`/`gate` cleanly into GEMM prologues/epilogues or single memory-bound passes. Note Gate-0 already showed PyTorch 2.11's unfused `nn.RMSNorm` warning was merely a dtype mismatch (`fp16` input vs `fp32` weight)! | Fix dtype matching + reuse `TransformerEngine` / `Liger-Kernel` / `kernels-community` first. Only wrap a Triton fused `AdaLN + gate` if shared-timestep broadcast across `B` **branched** trajectories avoids redundant weight/cond reads. |
| **Residual / block-output caching (TeaCache, DBCache, TaylorSeer)** | **USE_UPSTREAM** | `vipshop/cache-dit` already provides DBCache, TaylorSeer, TeaCache-style SCM, and hybrid caching across 60+ DiT families, integrated with `SGLang` and `xDiT` (`xfuser`). | Do NOT write a custom CUDA residual-cache framework. **WRAP_OR_EXTEND** only for *branch-divergence-aware* invalidation (sharing cached trunk residuals across sibling futures up to the branch step, then invalidating only diverged branches). |
| **Flow-matching ODE/SDE step updates (`x_{t+dt} = x_t + dt * v_theta`)** | **USE_UPSTREAM** | Trivial elementwise axpy/RK2/Euler updates; `torch.compile` / Triton hits memory roofline effortlessly. Zero justification for hand-written CUDA C++. | Keep in PyTorch/`torch.compile` (or Triton if fused with CFG combine + noise injection). |
| **Latent layout transforms (patchify/unpatchify, NCTHW↔NTHWC)** | **USE_UPSTREAM** | `torch.compile` Inductor + cuDNN/CUTLASS layout epilogues cover standard transpose/reshape fusion. | Use Inductor / cuDNN layouts; consider custom kernel only if fused directly into ring-KV scatter or VAE chunk handoff. |
| **CFG (Classifier-Free Guidance) fusion (`v_u + w * (v_c - v_u)`)** | **USE_UPSTREAM** *(dense)* / **WRAP_OR_EXTEND** *(branch-shared uncond)* | Dense CFG combine is 1–2 reads/writes; `xDiT` covers CFG parallelism across GPUs. | In branching rollouts where `B` action branches share **one** unconditional pass (1-to-B broadcast), fuse `v_u` broadcast + CFG + flow-matching Euler step in a single Triton kernel (`~20 lines`) rather than custom CUDA C++. |

---

## Track 3: Spatial Intelligence Kernels

| Candidate Primitive | Classification | Upstream Evidence & Gap Analysis | Recommended Action |
|---|---|---|---|
| **Batched `SE(3)` / `SO(3)` / `Sim(3)` Lie-group ops & Jacobians** | **USE_UPSTREAM** | `pypose/pypose` (batched quaternion-based `LieTensor` CUDA ops), `princeton-vl/lietorch` (CUDA `SE(3)`/`SO(3)` + tangent-space autograd), `kornia/kornia` (`kornia.geometry`), and `NVIDIA/warp` (JIT CUDA spatial kernels). Gate-0 showed RoboJEPA's `pose_update` dropped from `5.78 ms` host (`scipy`) to **`0.68 ms` host / `0.11 ms` GPU** (`0.2%` of step!) just by moving it to PyTorch GPU! | **USE_UPSTREAM** (`PyPose` / pure PyTorch GPU / `Warp`). Do NOT build custom `SE(3)` CUDA kernels unless robotics SLAM/planning profiling proves >5% step time. |
| **Equivariant `SE(3)`/`O(3)` tensor products & triangle ops** | **USE_UPSTREAM** | `NVIDIA/cuEquivariance` ships production CUDA kernels for Clebsch-Gordan tensor products and AlphaFold-3/Boltz-2 triangle attention & multiplicative updates. | Always use `cuEquivariance`. Never hand-roll CG tensor products. |
| **Depth reprojection & geometric image/feature warping** | **USE_UPSTREAM** | `kornia/kornia` (`DepthWarper`, `warp_frame_depth`), `facebookresearch/pytorch3d`, `nerfstudio-project/gsplat` (CUDA 3DGS + depth), `NVlabs/nvdiffrast` (CUDA rasterization/interpolation), `NVIDIA/warp`. | Use `Kornia` / `Warp` / `nvdiffrast` / `gsplat` for standard reprojection and rasterization. |
| **Visibility-aware multi-view feature aggregation (branching viewpoints / surgical or robotic scenes)** | **WRAP_OR_EXTEND** *(candidate `BUILD_NOVEL_BRANCHRT` if profiling justifies)* | While `gsplat`/`nvdiffrast`/`pytorch3d` handle rendering and z-buffer rasterization, **none** directly fuses *branched* multi-trajectory pose perturbations ($B$ hypothetical camera views against a **shared read-only** multi-view feature/depth buffer with occlusion/visibility masking) into a single zero-copy launch. | Audit target workload (e.g., GeoSurg / RoboJEPA multi-view) via Gate-0 `nsys` first; prototype in **NVIDIA Warp** or **Triton** before considering custom CUDA C++ / HF Kernel Hub. |

---

## Track 4: Numerical Computing Kernels

| Candidate Primitive | Classification | Upstream Evidence & Gap Analysis | Recommended Action |
|---|---|---|---|
| **Compensated / deterministic reductions (sum, mean, dot)** | **USE_UPSTREAM** *(CCCL)* / **WRAP_OR_EXTEND** *(Kahan/Neumaier)* | NVIDIA CCCL (`cuda::std::execution::env`) now supports configurable floating-point determinism (`run_to_run`, `gpu_to_gpu`) for `cub::DeviceReduce::Sum`! Note Kahan/Neumaier compensated summation is **not** a standard built-in in `torch.sum`, so rare catastrophic-cancellation reductions (e.g., long-horizon energy/reward drift checks or conformal calibration sums) may warrant a tiny Triton/CUDA helper. | Prefer **FP32/FP64 accumulation** + **CCCL deterministic `DeviceReduce`** for standard reductions. Write a small compensated-sum Triton/CUDA kernel only where measured FP32 error causes top-K flips or violates reproducibility invariants. |
| **Low-precision contractions (FP8 / MXFP8 / MXFP4 / NVFP4 / INT8 GEMM)** | **USE_UPSTREAM** | `NVIDIA/cutlass` (CuTe block-scaled GEMMs, grouped GEMMs), `cuBLASLt`, `NVIDIA/TransformerEngine` (FP8/NVFP4/MX recipes), `pytorch/ao`, and `nunchux-ai/nunchaku` (SVDQuant 4-bit DiT). | **Never** hand-roll dense GEMMs in BranchRT. Always dispatch to CUTLASS / cuBLASLt / TransformerEngine / `torchao`. |
| **Standard per-tensor / per-token / MXFP8 / NVFP4 quantization** | **USE_UPSTREAM** | `flashinfer.quantization` (`mxfp8_quantize`, `mxfp8_grouped_quantize`, `per_token_group_quant_8bit`), `pytorch/ao`, `TransformerEngine`, and `sgl-kernel`. | Use upstream for dense/standard quantized weights and LLM KV caches. Reserve BranchRT K1 `quant_i8_sym` strictly for **multi-layer pointer-table branching scatter + `strict_finite` + device index validation** (and benchmark `flashinfer.quantization` head-to-head on H200!). |
| **Precision-aware accumulation / Ozaki-scheme high-precision emulation** | **USE_UPSTREAM** *(research libs)* | Ozaki Scheme I/II emulations (e.g., `EmuGEMM` / `GEMMul8` on Hopper/Blackwell INT8/FP8 Tensor Cores) exist in HPC research; **not** needed for world-model rollout scoring where model epistemic error ($\sigma_{\text{model}}$) dominates FP16→FP32 rounding by orders of magnitude (see `research/conformal_branch_verify/CONFORMAL_STUDY_2026-12-28.md`!). | **NO-GO** for BranchRT v0.x. Only revisit if a scientific/physics simulator benchmark proves FP32/TF32 error breaks conservation laws. |

---

## Summary Decision Table for BranchRT Kernel Roadmap

| Classification | Count | Candidates |
|---|---:|---|
| **USE_UPSTREAM** *(pure)* | 11 | 1D RoPE+paged KV append, single-layer KV copy/index, TeaCache/DBCache residual caching, flow-matching Euler/ODE updates, latent layout transforms, batched `SE(3)`/`SO(3)` (`PyPose`/`LieTorch`/`Warp`), equivariant tensor products (`cuEquivariance`), depth reprojection/rasterization (`Kornia`/`gsplat`/`nvdiffrast`), dense FP8/INT8/MXFP4 GEMMs (`CUTLASS`/`TE`/`torchao`), standard quantization (`FlashInfer`/`torchao`/`TE`), Ozaki emulation (out of scope) |
| **USE_UPSTREAM / WRAP_OR_EXTEND** *(hybrid)* | 4 | CCCL `DeviceSegmentedTopK` (wrap only for deterministic tie-breaks), AdaLN/RMSNorm (wrap only for branch-shared conditioning), CFG fusion (Triton 1-to-B broadcast), deterministic/compensated reductions (CCCL + rare Kahan/Neumaier) |
| **WRAP_OR_EXTEND** | 3 | 4D axial RoPE + pre-rotated ring-KV append *(fix scalar/div-mod first!)*, K2 latent goal scoring *(re-benchmark vs fair fp16 `torch.compile` + Triton!)*, branched multi-view visibility-aware feature aggregation *(Gate-0 + Warp prototype first)* |
| **BUILD_NOVEL_BRANCHRT** | 2 | Multi-layer pointer-table K1 gather/scatter + `quant_i8_sym` + device alias/OOB validator, branch compaction & active-ring remapping *(Gate-0 first)* |
| **Total** | **20** | — |

### Immediate Action Before Publishing Anything to HF Kernel Hub
1. Fix the 3 kernel/benchmark defects uncovered in `reports/verification/AUDIT_2026-12-28.md` (`K2` fp32-vs-fp16 `torch.compile` bug, `axial_rope_kv` HtoD pointer-table alloc inside timing loop + scalar/div-mod code, `DLPACK_FLAG_BITMASK_READ_ONLY = 0x80 → 0x01`).
2. Benchmark **Triton** and **FlashInfer** directly against BranchRT's optimized K1 (`quant_i8_sym` on H200) and `axial_rope_kv` on Calder H200 (after installing Python dev headers so `torch.compile` actually runs!).
3. Package ONLY **WRAP_OR_EXTEND / BUILD_NOVEL_BRANCHRT** winners that survive Gate-0 + fair `torch.compile`/upstream baselines into `huggingface/kernels` (`build.toml`, `flake.nix`, `tvm-ffi`).
