# BranchRT: making branched world-model rollouts memory-bound, honestly

*A engineering write-up on building GPU-native branching infrastructure for latent world-model rollouts — what the profiler actually said, what we built, and what the numbers do and don't mean.*

---

## The problem: robots that think in parallel

When a robot evaluates candidate action sequences with a latent world model, it doesn't roll out one future — it rolls out dozens or hundreds. Every branch needs its own copy of the model's state: KV caches, ring buffers, latent summaries. The compute is the easy part. The cache motion is what kills you.

In eager PyTorch, each of those cache operations is a chain of small unfused kernels: index, copy, quantize, scatter, reduce — each with temporary allocations, each round-tripping through memory more times than the math requires. When you branch a rollout, you pay that cost per layer, per branch, per step.

BranchRT is a Rust execution engine plus three standalone CUDA kernels built to make those operations single-launch, validated, and memory-roofline-bound. This post is the honest version of what we measured — including the part where `torch.compile` initially beat one of our kernels, and what we did about it.

## Gate-0: profile first, or don't bother

Before writing any GPU code, we ran Nsight Systems against a RoboJEPA-22M branching rollout on a DGX Spark (GB10, `sm_121`). Two things fell out:

**1. Pure-Python mistakes dominated first.** Uncached RoPE cos/sin tables, CPU pose updates through scipy, host round-trips. Fixing those in pure Python — no custom kernels — cut step time **2.33–2.38×** (767 ms → 329 ms at batch 128). If you take one thing from this post: profile before you write CUDA. The biggest wins are often free.

**2. After those fixes, cache motion was the residual bottleneck.** The post-fix trace promoted `fused_axial_rope_kv_append` to the top kernel-time consumer (75 ms/step, 23–26% of step time), with KV gather/scatter and trajectory scoring close behind. Those became the three v0.1 kernels.

## The three kernels

**K1 — `kv_slot_gather_scatter`.** Single-launch, multi-layer strided gather/scatter over KV cache slots, with integrated int8 symmetric quantization/dequantization, sentinel handling, and a device-side validator (bounds, duplicate-write detection, alias overlap). Supports both canonical 6D strided layouts and per-layer pointer tables — 40 independent layer tensors, one launch.

**`fused_axial_rope_kv_append`.** Fuses axial rotary position embedding with the KV-cache append, eliminating a full intermediate pass.

**K2 — `traj_risk_reduce`.** Fused reduction scoring candidate trajectory latents against a reference (L1/L2/cosine), the per-branch scoring step inside the rollout loop.

## The correctness bar (the part we actually care about)

Speed numbers without correctness evidence are noise. Every kernel passes:

- **Randomized + adversarial parity** vs. a PyTorch reference: edge rows (all-zero, ±Inf, NaN), prime-length and non-contiguous strides, tail warps (1/31/32/33/65 ops), sentinel slots, empty op lists. K1: **38/38 checks**. RoPE/KV: **7/7**. K2: **11/11**, including masked-NaN-ignored and valid-NaN-propagates semantics.
- **All four `compute-sanitizer` tools** — memcheck, racecheck, initcheck, synccheck — **0 errors, 0 hazards**, on the final optimized binaries.
- **Three architectures**: NVIDIA GB10 (`sm_121`, ARM64 unified memory), L40S (`sm_89`), H200 (`sm_90`).

## The honest part: torch.compile is good

First benchmark round on L40S, we measured the customary thing — kernel vs. eager PyTorch — and got 6–12× speedups. Then a reviewer asked the right question: *how does it compare against `torch.compile`?*

TorchInductor is very good at simple dense elementwise-and-reduction fusion. Our first K1 quant kernel was **slower** than compile: 0.71–0.73× on contiguous shapes, and even slower against a compiled per-layer loop over separate tensors. The quant kernel read its input twice (once for the abs-max reduction, once to quantize), and compile didn't.

So we fixed it: a specialized contiguous `group_size=128` path that vector-loads four elements per lane into registers once, does the warp-level amax reduction, and writes packed 4-byte int8 stores. Re-validated: same 38/38 parity, all sanitizers re-run clean, then re-benchmarked.

**Final L40S numbers vs. `torch.compile` (steady-state, compile warmup excluded):**

| Workload | torch.compile | BranchRT | Result |
|---|---:|---:|---|
| K1 quant, contiguous | 672–682 GB/s | **702–710 GB/s** | **1.04× faster** |
| K1 dequant | 651–654 GB/s | **670–689 GB/s** | **1.03–1.06× faster** |
| K1 quant, 40 separate layers (ptr-table vs. compiled loop) | 707.8 GB/s | 706.5 GB/s | **0.998× — exact parity** |
| K2 trajectory-risk reduce | 6.81 ms | **3.79 ms / 674 GB/s** | **1.80× faster** |

The lessons embedded in that table:

- **Don't publish eager-Python speedups as your headline.** Compile is the baseline reviewers will ask about. Our 6–12× became 1.04× — real, but honest.
- **The strongest evidence is bandwidth, not speedup.** All three kernels independently land at ~670–710 GB/s on L40S, which is 75–80% of the device's nominal 864 GB/s. They're memory-roofline-bound — there's simply not much more to get for this arithmetic intensity. That also means the 1.04× quant win is close to the ceiling of what *any* implementation can do on this shape; the ceiling is the memory bus, not the kernel.
- **K2 is where custom kernels genuinely beat compile**: 1.8×. Fusing a multi-term reduction with masked-NaN semantics is beyond what Inductor fuses well, and it shows.

On H200, the identity/dequant paths scale to **2.2–2.6 TB/s** (HBM3e), with the single-launch 40-layer pointer-table copy at 2,190 GB/s — 1.9× faster than the best per-layer PyTorch loop. That's the BranchRT-specific value: compile can match us on dense math, but it doesn't give you one validated launch over 40 independent cache tensors with device-side bounds checking.

## What we are *not* claiming

- The quant result is scoped to contiguous `group_size=128`. Other group sizes and strided layouts fall back to the general kernel — not yet compile-competitive, not claimed.
- The Rust `cuda-oxide` ports compile and pass sanitizers but are slower than the CUDA C++ fallback. `cutile-rs` is scaffolded but blocked on CUDA/tileiras ≥ 13.2. The Rust-native path is a work in progress, and we'd rather say so.
- Hugging Face Kernel Hub packaging is staged but unpublished.
- An adjacent observation — that small fixed-size state (a few KB of per-environment memory) should be cheap to branch with the same machinery — is completely unmeasured. It's a future experiment, not a result.

## The runtime around the kernels

The kernels are the leaf nodes. Around them: a Rust workspace (63 tests passing, clippy-clean) with `branchrt-arena` (immutable prefix slabs, copy-on-write block tables, generation-checked handles — branch state without copying what you don't have to), `branchrt-sched` (memory-budget admission, deterministic scoring, cancellation, reproducible traces), `branchrt-mcp` (a typed 10-tool control plane schema), and PyO3 bindings. The invariants that matter: zero silent host copies, and a memory ledger that accounts for every byte the runtime allocates.

## Reproduce it

Everything is public at **github.com/Ryukijano/branchrt**: kernel sources and specs, the pure-Python references, the verification harnesses (`verify_*.py --bench --out-json`), the Slurm scripts used on each cluster, and the archived benchmark JSON and sanitizer logs under `reports/`. The kernel publication gate we hold ourselves to is written down in `docs/v01_kernel_shortlist.md` — seven required passes before any speedup claim, including the `torch.compile` comparison that caught our own overclaim.

*Hardware used: NVIDIA DGX Spark (GB10), University of Leeds Aire (L40S) and Calder (H200) clusters.*
