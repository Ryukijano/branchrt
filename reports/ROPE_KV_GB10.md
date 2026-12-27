# Stage 2 — Fused Axial RoPE + KV Append (GB10)

Generated: 2026-12-26 UTC

## Kernel evidence

- CUDA C++ fallback `branchrt-fused-axial-rope-kv 0.1.0` built for `sm_121a` (CUDA 13.0.88).
- Parity: **7/7 PASS** across fp32/fp16/bf16, multi-layer pointer table (`L=3`), optional Q/K bias, ring wraparound, and `ring_pos=-1` cache skip.
- GB10 benchmark (`L=7, B=128, Hq=Hkv=4, N=602, D=128, fp16`): **13.255 ms** (min 13.131, max 13.894), 208.4 GB/s effective over 2.762 GB R+W.
- Against Gate-0 post-fix seam (`rope 63.2 ms + kv_update 12.0 ms = 75.2 ms/step`): **5.67× seam speedup**; whole-step projection `329.35 → 267.4 ms` (**1.23×**). Target was ≤18 ms / ≥4× seam / ≥1.2× whole step.
- Compute Sanitizer: all 4 modes clean (`memcheck`, `racecheck`, `initcheck`, `synccheck`), raw logs in `reports/rope_kv_axial_*.log`.

## Pure-Python external shim

- `integrations/robojepa/cached_rope_pose.py`, `shim.py`, `verify_invariance.py` created without editing the research repo.
- Synthetic parity on local RTX 4060 CUDA: pose max diff `2.384e-07`, cached 1D rotate max diff `0.000e+00`, cached 4D fp16 table max diff Q `0.000e+00` / K `0.000e+00`.
- Synthetic decision invariance: `top1_flips=0`, elite-20 overlap `20/20`, max score delta `0.000e+00`.
- **Real 22M/1B checkpoint invariance is blocked on Isambard Clifton authentication.** Slurm/staging remains to run when login is refreshed.

## Remaining gaps

- `cuda-oxide` Rust track and `tvm-ffi`/HF packaging for this kernel not yet ported (CUDA C++ fallback is complete and verified).
- Cross-architecture Aire/Calder validation blocked on Duo login.
