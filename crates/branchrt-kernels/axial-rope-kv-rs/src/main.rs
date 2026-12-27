//! Standalone `cuda-oxide 0.2.1` implementation & self-test for the BranchRT
//! fused axial RoPE + pre-rotated K ring append (kernel #4 watch item,
//! `docs/v01_kernel_shortlist.md`).
//!
//! Semantics mirror the verified CUDA C++ fallback `cuda/axial_rope_kv.cu`
//! exactly: one launch rotates Q/K for L layers and writes rotated K into each
//! layer's ring KV cache. The only ABI difference is that per-layer pointer
//! tables are replaced by stacked contiguous layer blocks (cuda-oxide kernels
//! take slices, not device pointer arrays); layer `l` is selected by index
//! arithmetic instead of `blockIdx.z`.
//!
//! Pinned to Spark's verified toolchain (`TOOLCHAIN_PINS_SPARK.md`):
//!   - nightly-2026-08-28 (rustc 1.100.0-nightly, LLVM 23.1.0)
//!   - NVlabs/cuda-oxide rev 55fa80345539beebb59a657c2c4498cb591bf224
//!   - cuda-core 0.3.1, target sm_121a (GB10)
//!
//! Build/run on Spark (never locally):
//!   source ~/.cargo/env && cargo oxide run --release

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

// ---------------------------------------------------------------------------
// Dtype tags (mirror cuda/axial_rope_kv.cu)
// ---------------------------------------------------------------------------
const DTYPE_FP32: i64 = 0;
const DTYPE_FP16: i64 = 1;
const DTYPE_BF16: i64 = 2;

// Params layout for the u16 kernel (`params: &[i64]`):
//   [0]=L  [1]=B  [2]=Hq  [3]=Hkv  [4]=Nq  [5]=Nk  [6]=D
//   [7]=T_cache  [8]=S  [9]=dtype(1|2)  [10]=has_bias_q  [11]=has_bias_k
//   [12]=has_cache  [13]=has_k_out  [14]=has_ring_pos
// The f32 kernel uses the same layout with dtype fixed to 0.

#[cuda_module]
mod kernels {
    use super::*;

    // ----- bit-level dtype helpers (no libdevice dependency) ----------------

    /// Pure bit-level IEEE-754 half (`fp16`) -> `f32` (exact, incl. subnormals).
    #[inline(always)]
    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = ((h >> 10) & 0x1F) as u32;
        let mant = (h & 0x03FF) as u32;
        let bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut m = mant;
                let mut e: i32 = -14;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03FF;
                let exp32 = ((e + 127) as u32) << 23;
                sign | exp32 | (m << 13)
            }
        } else if exp == 31 {
            sign | 0x7F80_0000 | (mant << 13)
        } else {
            sign | ((exp + 112) << 23) | (mant << 13)
        };
        f32::from_bits(bits)
    }

    /// Round-to-nearest-even `f32` -> `fp16` bits (matches `__float2half_rn`
    /// for finite inputs and Inf; NaN collapses to canonical `0x7e00`).
    #[inline(always)]
    fn f32_to_f16_bits(x: f32) -> u16 {
        let b = x.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xff) as i32;
        let mant = b & 0x007f_ffff;
        if exp == 0xff {
            return sign | if mant != 0 { 0x7e00 } else { 0x7c00 };
        }
        let e = exp - 127 + 15;
        if e >= 31 {
            return sign | 0x7c00; // overflow -> Inf
        }
        if e <= 0 {
            if e < -10 {
                return sign; // underflow -> signed zero
            }
            let m = mant | 0x0080_0000;
            let shift = (14 - e) as u32; // 14..=24
            let half = (m + (1u32 << (shift - 1)) - 1 + ((m >> shift) & 1)) >> shift;
            return sign | (half as u16);
        }
        let half = ((e as u32) << 10) | ((mant + 0x0fff + ((mant >> 13) & 1)) >> 13);
        sign | (half as u16)
    }

    /// Pure bit-level `bf16` -> `f32`.
    #[inline(always)]
    fn bf16_bits_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    /// Round-to-nearest-even `f32` -> `bf16` bits (matches `__float2bfloat16_rn`;
    /// NaN collapses to canonical `0x7fc0`).
    #[inline(always)]
    fn f32_to_bf16_bits(x: f32) -> u16 {
        let b = x.to_bits();
        if (b & 0x7f80_0000) == 0x7f80_0000 && (b & 0x007f_ffff) != 0 {
            return 0x7fc0; // NaN
        }
        ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
    }

    #[inline(always)]
    fn load_f32_u16(base: &[u16], dtype: i64, off: i64) -> f32 {
        let w = base[off as usize];
        if dtype == DTYPE_FP16 {
            f16_bits_to_f32(w)
        } else {
            bf16_bits_to_f32(w)
        }
    }

    #[inline(always)]
    fn store_f32_u16(dst: &mut DisjointSlice<u16>, dtype: i64, off: i64, v: f32) {
        let w = if dtype == DTYPE_FP16 {
            f32_to_f16_bits(v)
        } else {
            f32_to_bf16_bits(v)
        };
        // SAFETY: each (b,h,n,pair) task owns a disjoint (d0,d0+1) output pair;
        // cache destinations are disjoint by (b,h,slot,s_idx,pair).
        unsafe {
            *dst.get_unchecked_mut(off as usize) = w;
        }
    }

    /// Fused axial RoPE + ring KV append, 16-bit words (fp16 / bf16).
    /// `q`, `k`, `q_out`, `k_out`, `cache` are stacked per-layer blocks:
    /// element index = `l * layer_elems + layer_offset`. `cos`/`sin`/`bias`/
    /// `ring_pos` are shared across layers, matching the .cu pointer-table ABI.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn axial_rope_kv_u16(
        q: &[u16],
        k: &[u16],
        cos_q: &[u16],
        sin_q: &[u16],
        cos_k: &[u16],
        sin_k: &[u16],
        bias_q: &[u16],
        bias_k: &[u16],
        ring_pos: &[i32],
        params: &[i64],
        mut q_out: DisjointSlice<u16>,
        mut k_out: DisjointSlice<u16>,
        mut cache: DisjointSlice<u16>,
    ) {
        let gid = thread::index_1d().get() as i64;

        let l_dim = params[0];
        let b_dim = params[1];
        let hq = params[2];
        let hkv = params[3];
        let nq = params[4];
        let nk = params[5];
        let d = params[6];
        let t_cache = params[7];
        let s_dim = params[8];
        let dtype = params[9];
        let has_bias_q = params[10] != 0;
        let has_bias_k = params[11] != 0;
        let has_cache = params[12] != 0;
        let has_k_out = params[13] != 0;
        let has_ring_pos = params[14] != 0;

        let pairs = d / 2;
        let q_total = b_dim * hq * nq * pairs;
        let k_total = b_dim * hkv * nk * pairs;
        let per_layer = q_total + k_total;
        let total = l_dim * per_layer;
        if gid >= total {
            return;
        }

        let q_layer = b_dim * hq * nq * d;
        let k_layer = b_dim * hkv * nk * d;
        let c_layer = b_dim * hkv * t_cache * s_dim * d;

        let l = gid / per_layer;
        let task = gid % per_layer;

        if task < q_total {
            // ---- Q rotation ----
            let mut rem = task;
            let pair = rem % pairs;
            rem /= pairs;
            let n = rem % nq;
            rem /= nq;
            let h = rem % hq;
            let b = rem / hq;
            let d0 = pair * 2;
            let xoff = l * q_layer + ((b * hq + h) * nq + n) * d + d0;
            let tab = n * d + d0;
            let mut x0 = load_f32_u16(q, dtype, xoff);
            let mut x1 = load_f32_u16(q, dtype, xoff + 1);
            if has_bias_q {
                let boff = (b * nq + n) * d + d0;
                x0 += load_f32_u16(bias_q, dtype, boff);
                x1 += load_f32_u16(bias_q, dtype, boff + 1);
            }
            let c = load_f32_u16(cos_q, dtype, tab);
            let s = load_f32_u16(sin_q, dtype, tab);
            let ooff = l * q_layer + ((b * hq + h) * nq + n) * d + d0;
            store_f32_u16(&mut q_out, dtype, ooff, x0 * c - x1 * s);
            store_f32_u16(&mut q_out, dtype, ooff + 1, x1 * c + x0 * s);
        } else {
            // ---- K rotation + k_out + ring cache append ----
            let mut rem = task - q_total;
            let pair = rem % pairs;
            rem /= pairs;
            let n = rem % nk;
            rem /= nk;
            let h = rem % hkv;
            let b = rem / hkv;
            let d0 = pair * 2;
            let xoff = l * k_layer + ((b * hkv + h) * nk + n) * d + d0;
            let tab = n * d + d0;
            let mut x0 = load_f32_u16(k, dtype, xoff);
            let mut x1 = load_f32_u16(k, dtype, xoff + 1);
            if has_bias_k {
                let boff = (b * nk + n) * d + d0;
                x0 += load_f32_u16(bias_k, dtype, boff);
                x1 += load_f32_u16(bias_k, dtype, boff + 1);
            }
            let c = load_f32_u16(cos_k, dtype, tab);
            let s = load_f32_u16(sin_k, dtype, tab);
            let y0 = x0 * c - x1 * s;
            let y1 = x1 * c + x0 * s;
            if has_k_out {
                let ooff = l * k_layer + ((b * hkv + h) * nk + n) * d + d0;
                store_f32_u16(&mut k_out, dtype, ooff, y0);
                store_f32_u16(&mut k_out, dtype, ooff + 1, y1);
            }
            if has_cache {
                let rp = if has_ring_pos {
                    ring_pos[b as usize] as i64
                } else {
                    0
                };
                if rp >= 0 && t_cache > 0 && s_dim > 0 {
                    let frame = n / s_dim;
                    let s_idx = n % s_dim;
                    let slot = (rp + frame) % t_cache;
                    let coff = l * c_layer
                        + ((b * hkv + h) * t_cache + slot) * s_dim * d
                        + s_idx * d
                        + d0;
                    store_f32_u16(&mut cache, dtype, coff, y0);
                    store_f32_u16(&mut cache, dtype, coff + 1, y1);
                }
            }
        }
    }

    /// Fused axial RoPE + ring KV append, fp32 (same index math, f32 slices).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn axial_rope_kv_f32(
        q: &[f32],
        k: &[f32],
        cos_q: &[f32],
        sin_q: &[f32],
        cos_k: &[f32],
        sin_k: &[f32],
        bias_q: &[f32],
        bias_k: &[f32],
        ring_pos: &[i32],
        params: &[i64],
        mut q_out: DisjointSlice<f32>,
        mut k_out: DisjointSlice<f32>,
        mut cache: DisjointSlice<f32>,
    ) {
        let gid = thread::index_1d().get() as i64;

        let l_dim = params[0];
        let b_dim = params[1];
        let hq = params[2];
        let hkv = params[3];
        let nq = params[4];
        let nk = params[5];
        let d = params[6];
        let t_cache = params[7];
        let s_dim = params[8];
        let has_bias_q = params[10] != 0;
        let has_bias_k = params[11] != 0;
        let has_cache = params[12] != 0;
        let has_k_out = params[13] != 0;
        let has_ring_pos = params[14] != 0;

        let pairs = d / 2;
        let q_total = b_dim * hq * nq * pairs;
        let k_total = b_dim * hkv * nk * pairs;
        let per_layer = q_total + k_total;
        let total = l_dim * per_layer;
        if gid >= total {
            return;
        }

        let q_layer = b_dim * hq * nq * d;
        let k_layer = b_dim * hkv * nk * d;
        let c_layer = b_dim * hkv * t_cache * s_dim * d;

        let l = gid / per_layer;
        let task = gid % per_layer;

        if task < q_total {
            let mut rem = task;
            let pair = rem % pairs;
            rem /= pairs;
            let n = rem % nq;
            rem /= nq;
            let h = rem % hq;
            let b = rem / hq;
            let d0 = pair * 2;
            let off = l * q_layer + ((b * hq + h) * nq + n) * d + d0;
            let tab = n * d + d0;
            let mut x0 = q[off as usize];
            let mut x1 = q[(off + 1) as usize];
            if has_bias_q {
                let boff = (b * nq + n) * d + d0;
                x0 += bias_q[boff as usize];
                x1 += bias_q[(boff + 1) as usize];
            }
            let c = cos_q[tab as usize];
            let s = sin_q[tab as usize];
            unsafe {
                *q_out.get_unchecked_mut(off as usize) = x0 * c - x1 * s;
                *q_out.get_unchecked_mut((off + 1) as usize) = x1 * c + x0 * s;
            }
        } else {
            let mut rem = task - q_total;
            let pair = rem % pairs;
            rem /= pairs;
            let n = rem % nk;
            rem /= nk;
            let h = rem % hkv;
            let b = rem / hkv;
            let d0 = pair * 2;
            let off = l * k_layer + ((b * hkv + h) * nk + n) * d + d0;
            let tab = n * d + d0;
            let mut x0 = k[off as usize];
            let mut x1 = k[(off + 1) as usize];
            if has_bias_k {
                let boff = (b * nk + n) * d + d0;
                x0 += bias_k[boff as usize];
                x1 += bias_k[(boff + 1) as usize];
            }
            let c = cos_k[tab as usize];
            let s = sin_k[tab as usize];
            let y0 = x0 * c - x1 * s;
            let y1 = x1 * c + x0 * s;
            if has_k_out {
                unsafe {
                    *k_out.get_unchecked_mut(off as usize) = y0;
                    *k_out.get_unchecked_mut((off + 1) as usize) = y1;
                }
            }
            if has_cache {
                let rp = if has_ring_pos {
                    ring_pos[b as usize] as i64
                } else {
                    0
                };
                if rp >= 0 && t_cache > 0 && s_dim > 0 {
                    let frame = n / s_dim;
                    let s_idx = n % s_dim;
                    let slot = (rp + frame) % t_cache;
                    let coff = l * c_layer
                        + ((b * hkv + h) * t_cache + slot) * s_dim * d
                        + s_idx * d
                        + d0;
                    unsafe {
                        *cache.get_unchecked_mut(coff as usize) = y0;
                        *cache.get_unchecked_mut((coff + 1) as usize) = y1;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Host-side reference (mirrors reference/axial_rope_kv_ref.py math in f32)
// ---------------------------------------------------------------------------

struct HostCase {
    l: usize,
    b: usize,
    hq: usize,
    hkv: usize,
    nq: usize,
    nk: usize,
    d: usize,
    t_cache: usize,
    s: usize,
    q: Vec<f32>,   // [L,B,Hq,Nq,D]
    k: Vec<f32>,   // [L,B,Hkv,Nk,D]
    cos_q: Vec<f32>,
    sin_q: Vec<f32>,
    cos_k: Vec<f32>,
    sin_k: Vec<f32>,
    bias_q: Option<Vec<f32>>, // [B,Nq,D] shared across layers
    bias_k: Option<Vec<f32>>,
    cache: Vec<f32>, // [L,B,Hkv,T,S,D]
    ring_pos: Vec<i32>,
}

fn host_ref_f32(c: &HostCase) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut qo = vec![0.0_f32; c.q.len()];
    let mut ko = vec![0.0_f32; c.k.len()];
    let mut cache = c.cache.clone();
    let pairs = c.d / 2;
    let q_layer = c.b * c.hq * c.nq * c.d;
    let k_layer = c.b * c.hkv * c.nk * c.d;
    let c_layer = c.b * c.hkv * c.t_cache * c.s * c.d;
    for l in 0..c.l {
        for b in 0..c.b {
            for h in 0..c.hq {
                for n in 0..c.nq {
                    for p in 0..pairs {
                        let d0 = p * 2;
                        let off = l * q_layer + ((b * c.hq + h) * c.nq + n) * c.d + d0;
                        let tab = n * c.d + d0;
                        let mut x0 = c.q[off];
                        let mut x1 = c.q[off + 1];
                        if let Some(bq) = &c.bias_q {
                            let boff = (b * c.nq + n) * c.d + d0;
                            x0 += bq[boff];
                            x1 += bq[boff + 1];
                        }
                        let cv = c.cos_q[tab];
                        let sv = c.sin_q[tab];
                        // FMA-fused forms match the device's contracted
                        // `a*b - c*d` lowering (bitwise parity for fp32).
                        qo[off] = x0.mul_add(cv, -(x1 * sv));
                        qo[off + 1] = x1.mul_add(cv, x0 * sv);
                    }
                }
            }
            for h in 0..c.hkv {
                for n in 0..c.nk {
                    for p in 0..pairs {
                        let d0 = p * 2;
                        let off = l * k_layer + ((b * c.hkv + h) * c.nk + n) * c.d + d0;
                        let tab = n * c.d + d0;
                        let mut x0 = c.k[off];
                        let mut x1 = c.k[off + 1];
                        if let Some(bk) = &c.bias_k {
                            let boff = (b * c.nk + n) * c.d + d0;
                            x0 += bk[boff];
                            x1 += bk[boff + 1];
                        }
                        let cv = c.cos_k[tab];
                        let sv = c.sin_k[tab];
                        let y0 = x0.mul_add(cv, -(x1 * sv));
                        let y1 = x1.mul_add(cv, x0 * sv);
                        ko[off] = y0;
                        ko[off + 1] = y1;
                        let rp = c.ring_pos[b] as i64;
                        if rp >= 0 && c.t_cache > 0 && c.s > 0 {
                            let frame = n / c.s;
                            let s_idx = n % c.s;
                            let slot = ((rp + frame as i64) % c.t_cache as i64) as usize;
                            let coff = l * c_layer
                                + ((b * c.hkv + h) * c.t_cache + slot) * c.s * c.d
                                + s_idx * c.d
                                + d0;
                            cache[coff] = y0;
                            cache[coff + 1] = y1;
                        }
                    }
                }
            }
        }
    }
    (qo, ko, cache)
}

// Host-side bit conversions (same algorithms as device for bitwise parity).
fn f16_bits_to_f32_host(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn f32_to_f16_bits_host(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x007f_ffff;
    if exp == 0xff {
        return sign | if mant != 0 { 0x7e00 } else { 0x7c00 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = (m + (1u32 << (shift - 1)) - 1 + ((m >> shift) & 1)) >> shift;
        return sign | (half as u16);
    }
    let half = ((e as u32) << 10) | ((mant + 0x0fff + ((mant >> 13) & 1)) >> 13);
    sign | (half as u16)
}

fn f32_to_bf16_bits_host(x: f32) -> u16 {
    let b = x.to_bits();
    if (b & 0x7f80_0000) == 0x7f80_0000 && (b & 0x007f_ffff) != 0 {
        return 0x7fc0;
    }
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

fn to_u16(v: &[f32], dtype: i64) -> Vec<u16> {
    v.iter()
        .map(|&x| {
            if dtype == DTYPE_FP16 {
                f32_to_f16_bits_host(x)
            } else {
                f32_to_bf16_bits_host(x)
            }
        })
        .collect()
}

fn from_u16(v: &[u16], dtype: i64) -> Vec<f32> {
    v.iter()
        .map(|&w| {
            if dtype == DTYPE_FP16 {
                f16_bits_to_f32_host(w)
            } else {
                f32::from_bits((w as u32) << 16)
            }
        })
        .collect()
}

// Deterministic pseudo-random host data (xorshift, no external crates).
struct Rng(u64);
impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        // uniform in (-1.5, 1.5)
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 3.0 - 1.5
    }
    fn fill(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
}

fn make_params(c: &HostCase, dtype: i64) -> Vec<i64> {
    vec![
        c.l as i64,
        c.b as i64,
        c.hq as i64,
        c.hkv as i64,
        c.nq as i64,
        c.nk as i64,
        c.d as i64,
        c.t_cache as i64,
        c.s as i64,
        dtype,
        c.bias_q.is_some() as i64,
        c.bias_k.is_some() as i64,
        1, // has_cache
        1, // has_k_out
        1, // has_ring_pos
    ]
}

fn total_tasks(c: &HostCase) -> usize {
    c.l * (c.b * c.hq * c.nq + c.b * c.hkv * c.nk) * (c.d / 2)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn bit_mismatches(a: &[u16], b: &[u16]) -> usize {
    a.iter().zip(b.iter()).filter(|(x, y)| x != y).count()
}

fn run_u16_case(
    module: &kernels::LoadedModule,
    stream: &cuda_core::CudaStream,
    c: &HostCase,
    dtype: i64,
    name: &str,
) -> Result<bool, Box<dyn std::error::Error>> {
    let q16 = to_u16(&c.q, dtype);
    let k16 = to_u16(&c.k, dtype);
    let cq16 = to_u16(&c.cos_q, dtype);
    let sq16 = to_u16(&c.sin_q, dtype);
    let ck16 = to_u16(&c.cos_k, dtype);
    let sk16 = to_u16(&c.sin_k, dtype);
    let bq16 = c
        .bias_q
        .as_ref()
        .map(|v| to_u16(v, dtype))
        .unwrap_or_else(|| vec![0u16; 1]);
    let bk16 = c
        .bias_k
        .as_ref()
        .map(|v| to_u16(v, dtype))
        .unwrap_or_else(|| vec![0u16; 1]);
    let cache16 = to_u16(&c.cache, dtype);
    let params = make_params(c, dtype);

    let d_q = DeviceBuffer::from_host(stream, &q16)?;
    let d_k = DeviceBuffer::from_host(stream, &k16)?;
    let d_cq = DeviceBuffer::from_host(stream, &cq16)?;
    let d_sq = DeviceBuffer::from_host(stream, &sq16)?;
    let d_ck = DeviceBuffer::from_host(stream, &ck16)?;
    let d_sk = DeviceBuffer::from_host(stream, &sk16)?;
    let d_bq = DeviceBuffer::from_host(stream, &bq16)?;
    let d_bk = DeviceBuffer::from_host(stream, &bk16)?;
    let d_rp = DeviceBuffer::from_host(stream, &c.ring_pos)?;
    let d_p = DeviceBuffer::from_host(stream, &params)?;
    let mut d_qo = DeviceBuffer::<u16>::zeroed(stream, q16.len())?;
    let mut d_ko = DeviceBuffer::<u16>::zeroed(stream, k16.len())?;
    let mut d_cache = DeviceBuffer::from_host(stream, &cache16)?;

    let total = total_tasks(c) as u32;
    let prep = module.prepare_axial_rope_kv_u16(LaunchConfig1D::new(total.div_ceil(256), 256, 0))?;
    module.axial_rope_kv_u16(
        stream, &prep, &d_q, &d_k, &d_cq, &d_sq, &d_ck, &d_sk, &d_bq, &d_bk, &d_rp, &d_p,
        &mut d_qo, &mut d_ko, &mut d_cache,
    )?;

    let qo16 = d_qo.to_host_vec(stream)?;
    let ko16 = d_ko.to_host_vec(stream)?;
    let co16 = d_cache.to_host_vec(stream)?;

    // Reference: f32 math on the *quantized* inputs, then RNE to dtype bits.
    let c_ref = HostCase {
        q: from_u16(&q16, dtype),
        k: from_u16(&k16, dtype),
        cos_q: from_u16(&cq16, dtype),
        sin_q: from_u16(&sq16, dtype),
        cos_k: from_u16(&ck16, dtype),
        sin_k: from_u16(&sk16, dtype),
        bias_q: c.bias_q.as_ref().map(|_| from_u16(&bq16, dtype)),
        bias_k: c.bias_k.as_ref().map(|_| from_u16(&bk16, dtype)),
        cache: from_u16(&cache16, dtype),
        l: c.l, b: c.b, hq: c.hq, hkv: c.hkv, nq: c.nq, nk: c.nk,
        d: c.d, t_cache: c.t_cache, s: c.s,
        ring_pos: c.ring_pos.clone(),
    };
    let (rqo, rko, rco) = host_ref_f32(&c_ref);
    let eq = to_u16(&rqo, dtype);
    let ek = to_u16(&rko, dtype);
    let ec = to_u16(&rco, dtype);
    let mq = bit_mismatches(&qo16, &eq);
    let mk = bit_mismatches(&ko16, &ek);
    let mc = bit_mismatches(&co16, &ec);
    let md = max_abs_diff(&from_u16(&qo16, dtype), &rqo)
        .max(max_abs_diff(&from_u16(&ko16, dtype), &rko))
        .max(max_abs_diff(&from_u16(&co16, dtype), &rco));
    let ok = mq == 0 && mk == 0 && mc == 0;
    println!(
        "  [{}] {} bit_mismatch q={} k={} cache={} max_abs={:.3e}",
        if ok { "PASS" } else { "FAIL" },
        name, mq, mk, mc, md
    );
    Ok(ok)
}

fn run_f32_case(
    module: &kernels::LoadedModule,
    stream: &cuda_core::CudaStream,
    c: &HostCase,
    name: &str,
) -> Result<bool, Box<dyn std::error::Error>> {
    let bq = c.bias_q.clone().unwrap_or_else(|| vec![0.0_f32; 1]);
    let bk = c.bias_k.clone().unwrap_or_else(|| vec![0.0_f32; 1]);
    let params = make_params(c, DTYPE_FP32);

    let d_q = DeviceBuffer::from_host(stream, &c.q)?;
    let d_k = DeviceBuffer::from_host(stream, &c.k)?;
    let d_cq = DeviceBuffer::from_host(stream, &c.cos_q)?;
    let d_sq = DeviceBuffer::from_host(stream, &c.sin_q)?;
    let d_ck = DeviceBuffer::from_host(stream, &c.cos_k)?;
    let d_sk = DeviceBuffer::from_host(stream, &c.sin_k)?;
    let d_bq = DeviceBuffer::from_host(stream, &bq)?;
    let d_bk = DeviceBuffer::from_host(stream, &bk)?;
    let d_rp = DeviceBuffer::from_host(stream, &c.ring_pos)?;
    let d_p = DeviceBuffer::from_host(stream, &params)?;
    let mut d_qo = DeviceBuffer::<f32>::zeroed(stream, c.q.len())?;
    let mut d_ko = DeviceBuffer::<f32>::zeroed(stream, c.k.len())?;
    let mut d_cache = DeviceBuffer::from_host(stream, &c.cache)?;

    let total = total_tasks(c) as u32;
    let prep = module.prepare_axial_rope_kv_f32(LaunchConfig1D::new(total.div_ceil(256), 256, 0))?;
    module.axial_rope_kv_f32(
        stream, &prep, &d_q, &d_k, &d_cq, &d_sq, &d_ck, &d_sk, &d_bq, &d_bk, &d_rp, &d_p,
        &mut d_qo, &mut d_ko, &mut d_cache,
    )?;

    let qo = d_qo.to_host_vec(stream)?;
    let ko = d_ko.to_host_vec(stream)?;
    let co = d_cache.to_host_vec(stream)?;

    let (rqo, rko, rco) = host_ref_f32(c);
    let md = max_abs_diff(&qo, &rqo)
        .max(max_abs_diff(&ko, &rko))
        .max(max_abs_diff(&co, &rco));
    let ok = md == 0.0;
    println!(
        "  [{}] {} max_abs={:.3e}",
        if ok { "PASS" } else { "FAIL" },
        name, md
    );
    Ok(ok)
}

fn make_case(l: usize, bias: bool, seed: u64, ring_sentinel: bool) -> HostCase {
    let (b, hq, hkv, nq, nk, d, t, s) = (2_usize, 2, 2, 6, 6, 8, 3, 3);
    let mut rng = Rng(0x9e3779b97f4a7c15 ^ seed);
    HostCase {
        q: rng.fill(l * b * hq * nq * d),
        k: rng.fill(l * b * hkv * nk * d),
        cos_q: rng.fill(nq * d),
        sin_q: rng.fill(nq * d),
        cos_k: rng.fill(nk * d),
        sin_k: rng.fill(nk * d),
        bias_q: if bias { Some(rng.fill(b * nq * d)) } else { None },
        bias_k: if bias { Some(rng.fill(b * nk * d)) } else { None },
        cache: vec![0.0; l * b * hkv * t * s * d],
        ring_pos: if ring_sentinel { vec![t as i32 - 1, -1] } else { vec![t as i32 - 1, 0] },
        l, b, hq, hkv, nq, nk, d, t_cache: t, s,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    // SAFETY: owns the embedded device module generated from `mod kernels`.
    let module = unsafe { kernels::load(&ctx)? };

    println!("axial-rope-kv-rs cuda-oxide selftest (sm_121a)");
    let mut all_ok = true;

    // f32: parity must be bitwise (identical f32 math order on both sides).
    for (bias, tag) in [(false, "biasFalse"), (true, "biasTrue")] {
        let c = make_case(3, bias, 7, false);
        all_ok &= run_f32_case(&module, &stream, &c, &format!("f32_{}", tag))?;
    }
    // fp16 / bf16: bitwise vs host RNE emulation of the same math.
    for (dtype, dtname) in [(DTYPE_FP16, "fp16"), (DTYPE_BF16, "bf16")] {
        for (bias, tag) in [(false, "biasFalse"), (true, "biasTrue")] {
            let c = make_case(3, bias, 11, false);
            all_ok &= run_u16_case(&module, &stream, &c, dtype, &format!("u16_{}_{}", dtname, tag))?;
        }
    }
    // Sentinel ring_pos=-1: cache write skipped for that batch element,
    // k_out still written (f32 path).
    {
        let c = make_case(2, false, 13, true);
        all_ok &= run_f32_case(&module, &stream, &c, "f32_ring_sentinel")?;
        let c16 = make_case(2, false, 13, true);
        all_ok &= run_u16_case(&module, &stream, &c16, DTYPE_FP16, "u16_fp16_ring_sentinel")?;
    }

    if all_ok {
        println!("PASSED: all selftest checks");
        Ok(())
    } else {
        eprintln!("FAILED: see mismatch counts above");
        std::process::exit(1);
    }
}
