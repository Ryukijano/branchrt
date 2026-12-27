# X/Twitter thread — BranchRT
# (Each block is one post. Trim hashtags/links to taste.)

--- POST 1 ---
BranchRT: GPU-native branching for world-model rollouts — now validated on 3 GPU architectures.

The honest version, including where torch.compile beat us and what we did about it. 🧵

--- POST 2 ---
The problem: when a robot evaluates candidate action sequences with a latent world model, it doesn't roll out one future — it rolls out hundreds.

Every branch needs model state copied, quantized, gathered, scored. In eager PyTorch that's chains of small unfused kernels + temp allocations. Cache motion dominates, not compute.

--- POST 3 ---
Rule zero: profile before writing CUDA.

Nsight on a RoboJEPA-22M branching rollout showed pure-Python mistakes first (uncached RoPE tables, host round-trips). Fixing those alone: 2.33–2.38× faster steps. No custom kernels needed.

The residual bottleneck after fixes: cache motion. That became 3 kernels.

--- POST 4 ---
The kernels:

• K1 kv_slot_gather_scatter — single launch across 40 independent layer caches, w/ int8 quant + device-side bounds validation
• fused_axial_rope_kv_append — RoPE + cache append in one pass
• K2 traj_risk_reduce — fused per-branch trajectory scoring

--- POST 5 ---
Correctness first:

• 38/38, 7/7, 11/11 parity checks vs reference — incl. NaN/Inf semantics, prime strides, tail warps, sentinels
• all 4 compute-sanitizer tools: 0 errors, 0 hazards
• GB10 (sm_121) + L40S (sm_89) + H200 (sm_90)

--- POST 6 ---
Now the honest part. First round we benchmarked vs eager PyTorch: 6–12× speedups. A reviewer asked: what about torch.compile?

Answer: compile beat our quant kernel. 0.71×. Inductor fuses dense reduction+quantize well; our kernel read memory twice.

--- POST 7 ---
So we fixed it — vectorized register-resident quant path — re-ran all 38 parity checks and all 4 sanitizers, then re-measured vs torch.compile:

• K1 quant: 1.04× faster (702–710 GB/s)
• K1 dequant: 1.03–1.06× faster
• K1 40-layer ptr-table: exact parity with compiled loop
• K2: 1.80× faster

--- POST 8 ---
The number that actually matters: ~670–710 GB/s on L40S is 75–80% of the memory bus.

These kernels are roofline-bound. Speedup-vs-eager is marketing; bandwidth-vs-peak is physics. There isn't much headroom left for ANY implementation at this arithmetic intensity — that's the real result.

--- POST 9 ---
On H200 the same kernels scale to 2.2–2.6 TB/s. The 40-layer single-launch copy: 2,190 GB/s, 1.9× the best per-layer PyTorch loop.

torch.compile can match dense math. It won't give you one validated launch over 40 independent cache tensors with device-side bounds checking.

--- POST 10 ---
What we're NOT claiming:

• quant win is scoped to contiguous group-128 fast path
• Rust cuda-oxide ports pass sanitizers but aren't at C++ perf yet
• HF Kernel Hub packaging staged, not published

Everything public — kernels, harnesses, bench JSONs, sanitizer logs: github.com/Ryukijano/branchrt

--- POST 11 ---
Meta-lesson for kernel posts: measure against torch.compile, report bandwidth-vs-peak, archive the sanitizer logs.

If your 10× becomes 1.04× against compile but you're at 80% of the memory bus — you don't have a marketing problem, you have the truth. Ship the truth.
