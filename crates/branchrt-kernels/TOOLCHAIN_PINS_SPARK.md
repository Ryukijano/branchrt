# Verified Toolchain Pins — DGX Spark (`spark-1240-tailscale`)

> **Inspection mode:** Strictly read-only SSH inspection on **2026-12-25 UTC**. Nothing in `~/projects/cuda-oxide-demo` or elsewhere on Spark was modified, built, or launched.  
> **Scope rule:** Every version, commit SHA, path, checksum, and flag below was read directly from live Spark output; no inferred or unverified pins are included.

---

## 1. Host & GPU

| Item | Verified Value |
|---|---|
| Hostname / user / arch | `spark-1240` (`spark-1240-tailscale`), user `aimsgroupuol`, `aarch64-unknown-linux-gnu` |
| GPU / Compute Capability | `NVIDIA GB10`, compute capability **`12.1`** (`sm_121` / `sm_121a`) |
| Driver | `580.173.02` (`nvidia-smi` reports `memory.total [N/A]` for unified memory) |
| Unified RAM | `121Gi` total, `18Gi` used, `103Gi` available (`free -h`) |
| Disk (`/dev/nvme0n1p2`) | `3.7T` total, `2.9T` used, **`628G` free (`83%` used)** |
| `perf_event_paranoid` | `4` *(may restrict `ncu` hardware counters without elevated permissions)* |

---

## 2. Verified `cuda-oxide` Demo Pins (`~/projects/cuda-oxide-demo`)

*(Note: `~/cuda-oxide-demo` is a symlink to `~/projects/cuda-oxide-demo`.)*

### Directory contents (top-level)
- `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `README.md`, `.gitignore`, `src/main.rs`
- Pre-generated IR/PTX outputs at root: `cuda_oxide_demo.ll` (6,723 B), `cuda_oxide_demo.opt.ll` (3,168 B), `cuda_oxide_demo.ptx` (2,009 B)
- `.oxide-artifacts/cuda_oxide_demo/aarch64-unknown-linux-gnu` (directory only; no files inside)
- `target/` (Cargo build artifacts)
- **No `build.rs` or custom shell build script** is present; `README.md` uses `cargo oxide doctor` and `cargo oxide run`.

### `Cargo.toml` (verbatim)
```toml
[package]
name = "cuda-oxide-demo"
version = "0.1.0"
edition = "2024"

[workspace]

[dependencies]
cuda-device = { git = "https://github.com/NVlabs/cuda-oxide.git" }
cuda-host = { git = "https://github.com/NVlabs/cuda-oxide.git" }
# Shared host-side runtime, published from NVlabs/cutile-rs.
cuda-core = "0.3.1"
```

### `rust-toolchain.toml` (verbatim)
```toml
[toolchain]
channel = "nightly-2026-08-28"
components = ["rust-src", "rustc-dev", "rust-analyzer", "clippy", "rustfmt", "llvm-tools"]
```

### Exact locked versions (`Cargo.lock` + `~/.cargo/.crates2.json` + `~/.cargo/cuda-oxide/`)

| Component | Exact Verified Pin |
|---|---|
| `cargo-oxide` CLI | **`0.2.1`** (`git+https://github.com/NVlabs/cuda-oxide.git#55fa80345539beebb59a657c2c4498cb591bf224`, release profile, target `aarch64-unknown-linux-gnu`) |
| `cuda-oxide` git rev | **`55fa80345539beebb59a657c2c4498cb591bf224`** *(matches `~/.cargo/cuda-oxide/source-rev.txt`)* |
| Locked git crates (`#55fa8034...`) | `cuda-device 0.2.1`, `cuda-host 0.2.1`, `cuda-macros 0.2.1`, `cuda-artifact-finalizer 0.2.1`, `cuda-target-spec 0.1.0`, `libnvvm-sys 0.2.1`, `nvjitlink-sys 0.2.1`, `ptx-parse 0.1.0`, `reserved-oxide-symbols 0.2.1` |
| `cuda-core` (crates.io) | **`0.3.1`** (checksum `84bdb592a2844148fb13bdfbbab158879f56916bde1d1a1b6580ca27f23850cd`) |
| Pinned nightly `rustc` | `rustc 1.100.0-nightly (e457a7b0d 2026-08-27)` (`commit-hash: e457a7b0d326d67b4322ef0d11bd715cfaeda48f`, **LLVM `23.1.0`**) — matches `~/.cargo/cuda-oxide/toolchain-fingerprint.txt` |
| Pinned nightly `cargo` | `cargo 1.100.0-nightly (e8cb624d5 2026-08-22)` |
| Installed nightly components | `cargo`, `clippy`, `llvm-tools`, `rust-analyzer`, `rust-src`, `rust-std`, `rustc`, `rustc-dev`, `rustfmt` (`aarch64-unknown-linux-gnu`) |
| Default Rust toolchain (outside demo) | `1.95-aarch64-unknown-linux-gnu` (`rustc 1.95.0 (59807616e 2026-04-14)`, `cargo 1.95.0 (f2d3ce0bd 2026-03-21)`); `stable-aarch64-unknown-linux-gnu` also installed |
| Prebuilt codegen plugin | `~/.cargo/cuda-oxide/librustc_codegen_cuda.so` (`401,411,624 B`, Sep 30 19:44) |
| Cargo git cache DBs (`~/.cargo/git/db/`) | `cuda-oxide-6d394bb007f5e114`, `cuda-tile-6ade04a283fbb997`, `pliron-9a7b9a8b55345c4e` *(note: `cuda-tile` and `pliron` do **not** appear in `cuda-oxide-demo/Cargo.lock`; `~/.cargo/git/checkouts/cuda-oxide-6d394bb007f5e114/` is empty)* |

### Verified `sm_121` codegen targets (`cuda_oxide_demo.ptx` & `cuda_oxide_demo.opt.ll`)
- PTX ISA version: **`.version 8.8`**
- PTX target: **`.target sm_121a`** *(architecture-accelerated GB10 suffix `a`)*
- Address size: **`.address_size 64`**
- LLVM IR triple: `target triple = "nvptx64-nvidia-cuda"`
- LLVM IR datalayout: `target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"`
- Kernel annotations used in `src/main.rs`: `#[cuda_module]`, `#[kernel]`, `#[launch_bounds(256)]`, `#[launch_contract(domain = 1, block = (256, 1, 1))]`, `DisjointSlice<f32>`, `PreparedLaunch` via `module.prepare_vecadd(LaunchConfig1D::new(...))`.
- *(No explicit `sm_121` CLI flag file exists in `~/projects/cuda-oxide-demo`; `cargo-oxide` auto-targets `sm_121a` for the local GB10.)*

---

## 3. CUDA Toolkit & Profilers (`/usr/local/cuda-13.0`)

- Symlinks: `/usr/local/cuda -> /etc/alternatives/cuda -> /usr/local/cuda-13.0` and `/usr/local/cuda-13 -> /etc/alternatives/cuda-13 -> /usr/local/cuda-13.0`.
- `version.json` excerpts:
  - `cuda` (SDK): **`13.0.3`**
  - `cuda_crt`: **`13.0.88`**
  - `cuda_cccl`: **`13.0.85`** *(note: pre-3.3.0 — does **not** include CCCL 3.3.0's `cub::DeviceSegmentedTopK`!)*
  - `cuda_cudart`: **`13.0.96`**
  - `cuda_cupti`: **`13.0.85`**
  - `cuda_cuobjdump` / `cuda_gdb` / `cuda_cuxxfilt` / `cuda_ctadvisor`: **`13.0.85`**
- `/usr/local/cuda-13.0/bin/nvcc --version`: **`release 13.0, V13.0.88`** (`Build cuda_13.0.r13.0/compiler.36424714_0`)
- `/usr/local/cuda-13.0/bin/compute-sanitizer --version`: **`2025.3.1.0 (build 36400806)`**
- `/usr/local/cuda-13.0/bin/nsys --version`: **`2025.3.2.474-253236389321v0`**
- `/usr/local/cuda-13.0/bin/ncu --version`: **`2025.3.1.0 (build 36398880)`**
- Also present in `/usr/local/cuda-13.0/bin`: `ptxas`, `cuobjdump`, `nvdisasm`, `nvcc.profile`.
- **System `tileiras`:** `/usr/local/cuda-13.0/bin/tileiras` is **NOT present**.
- **PATH caveat observed:** `bash -lc` had `/usr/local/cuda/bin` in `PATH` yet returned `nvcc: command not found` on the first probe, whereas `/usr/local/cuda/bin/nvcc` and `/usr/local/cuda-13.0/bin/nvcc` are both directly executable. Scripts should reference `/usr/local/cuda-13.0/bin/...` explicitly (and source `~/.cargo/env` for `cargo-oxide`/`rustc`).

---

## 4. `cutile-rs` / `cuda-tile` / Python & Packaging Tool Check

- **`cutile-rs` source checkout anywhere in `~` (maxdepth 4):** **NOT found** *(only `cuda-oxide-demo` and the bare git cache entry `~/.cargo/git/db/cuda-tile-6ade04a283fbb997`, which is not locked by `cuda-oxide-demo`)*.
- **Python `cuda-tile` labs present:**
  - `~/AIMSgeneral/cuda-blackwell-labs/projects/33_cutile_python/` (`requirements.txt`: `cuda-tile[tileiras]>=1.5.0`, `numpy>=2.0`, `cupy-cuda13x>=14.0`). Its Python 3.13 `venv` has **`cuda-tile 1.5.0`**, `numpy 2.5.2`, and **`nvidia_cuda_tileiras-13.3.36`** at:
    `~/AIMSgeneral/cuda-blackwell-labs/projects/33_cutile_python/venv/lib/python3.13/site-packages/nvidia/cu13/bin/tileiras`
  - `~/AIMSgeneral/cuda-blackwell-labs/projects/37_cutile_advanced/` (same `requirements.txt`).
- **`~/aimsenv/bin/python` (`3.12.3`):**
  - Installed: **`torch 2.11.0+cu130`**, **`numpy 2.4.3`**, **`cuda.bindings 13.0.3`**.
  - **Missing:** `pytest`, `cuda.tile`, `tvm_ffi`.
- **Missing on Spark `PATH`:** `hf-kernel-builder`, `kernel-builder`, `nix`, `clang`, `lean`, `tvm-ffi-config`.

---

## 5. Implications for `branchrt-kernels`

1. Pin `cargo-oxide` projects to **`nightly-2026-08-28`** + `NVlabs/cuda-oxide` rev **`55fa80345539beebb59a657c2c4498cb591bf224`** + `cuda-core = "0.3.1"` so builds reuse the cached `~/.cargo/cuda-oxide/librustc_codegen_cuda.so` without rebuilding the compiler plugin (saves substantial time and disk on `83%`-full root filesystem).
2. Always note **CUDA `13.0.88` / CCCL `13.0.85`** on Spark when comparing against upstream docs: `tileiras` comes from `nvidia_cuda_tileiras-13.3.36` (not `/usr/local/cuda-13.0/bin/`), and CCCL 3.3.0 (`DeviceSegmentedTopK`) is **not** installed in `/usr/local/cuda-13.0/`.
3. Local Windows PC (`RyukijanoZ`) has `torch 2.11.0+cu128`, `numpy 2.5.4`, `pytest 9.2.0` — use local for reference pytest validation; use Spark (`~/aimsenv` + CUDA 13.0) for `cuda-oxide` / `.cu` builds and `compute-sanitizer`.
4. To package for Hugging Face Kernel Hub (`hf-kernel-builder` + `tvm-ffi` + Nix), those tools must be installed separately (not currently on Spark `PATH`).
