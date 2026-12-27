//! Standalone `cuda-oxide 0.2.1` library for BranchRT Kernel #1:
//! `kv_slot_gather_scatter` (multi-layer 6D strided identity + quant_i8_sym /
//! dequant_i8_sym, small-group quant, device index validator, pointer-table
//! variant).
//!
//! Spec: `../SPEC_KV_GATHER_SCATTER.md`. Fallback track: `../cuda/kv_gather_scatter.cu`
//! (verified 38/38 on GB10). This crate tracks the same semantics.
//!
//! Pinned to Spark's verified toolchain:
//!   - nightly-2026-08-28 (rustc 1.100.0-nightly, LLVM 23.1.0)
//!   - NVlabs/cuda-oxide rev 55fa80345539beebb59a657c2c4498cb591bf224
//!   - cuda-core 0.3.1, target sm_121a (GB10)
//!
//! Status (v0.1.1 dev): forward-only. `identity` backward is provided
//! host-side as deterministic fp64 scatter-add (`identity_backward_host_f64`);
//! no device-side autograd yet. `quant_i8_sym` / `dequant_i8_sym` are
//! non-differentiable in v0.1 per spec §7.5.

use std::time::Instant;

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread, warp};
use cuda_host::cuda_module;

/// Error bitmask values shared with `cuda/kv_gather_scatter.cu`.
pub const ERR_NON_FINITE: i32 = 1 << 0;
pub const ERR_NEG_INDEX: i32 = 1 << 1;
pub const ERR_OOB_INDEX: i32 = 1 << 2;
pub const ERR_DUP_DST: i32 = 1 << 3;
pub const ERR_ALIAS_RW: i32 = 1 << 4;

#[cuda_module]
mod kernels {
    use super::*;

    /// Pure bit-level IEEE-754 half (`fp16`) -> `f32` conversion (no libdevice dependency).
    #[inline(always)]
    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = ((h >> 10) & 0x1F) as u32;
        let mant = (h & 0x03FF) as u32;
        let bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                // Subnormal fp16 -> normalize to fp32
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

    /// Pure bit-level `bf16` -> `f32` conversion.
    #[inline(always)]
    fn bf16_bits_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    /// `f32` -> `fp16` bits, IEEE-754 round-to-nearest-even. NaN -> 0x7e00|sign,
    /// overflow/Inf -> 0x7c00|sign. Matches `__float2half_rn` semantics.
    #[inline(always)]
    fn f32_to_f16_bits(x: f32) -> u16 {
        let b = x.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp_f = ((b >> 23) & 0xff) as i32;
        let mant = b & 0x007f_ffff;
        if exp_f == 0xff {
            if mant != 0 {
                return sign | 0x7e00; // NaN (quieted)
            }
            return sign | 0x7c00; // Inf
        }
        let e = exp_f - 127 + 15;
        if e >= 31 {
            return sign | 0x7c00; // overflow -> Inf
        }
        if e <= 0 {
            if e < -10 {
                return sign; // underflow -> 0
            }
            let m = mant | 0x0080_0000;
            let shift = (14 - e) as u32; // 14..=24
            let half = 1u32 << (shift - 1);
            let rem = m & ((1u32 << shift) - 1);
            let mut h = m >> shift;
            if rem > half || (rem == half && (h & 1) == 1) {
                h += 1;
            }
            return sign | (h as u16);
        }
        let mut h = ((e as u32) << 10) | (mant >> 13);
        let rem = mant & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
            h += 1;
        }
        sign | (h as u16)
    }

    /// `f32` -> `bf16` bits, round-to-nearest-even with NaN quieted.
    /// Matches `__float2bfloat16_rn` semantics.
    #[inline(always)]
    fn f32_to_bf16_bits(x: f32) -> u16 {
        let b = x.to_bits();
        if x.is_nan() {
            return (((b >> 16) as u16) | 0x0040) | 0x7f80; // quiet NaN
        }
        let r = (b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16;
        r as u16
    }

    /// Pack two `f32` -> two fp16 bits into one `u32` (lo = first element).
    #[inline(always)]
    fn pack_f16x2(a: f32, b: f32) -> u32 {
        (f32_to_f16_bits(a) as u32) | ((f32_to_f16_bits(b) as u32) << 16)
    }

    /// Pack two `f32` -> two bf16 bits into one `u32` (lo = first element).
    #[inline(always)]
    fn pack_bf16x2(a: f32, b: f32) -> u32 {
        (f32_to_bf16_bits(a) as u32) | ((f32_to_bf16_bits(b) as u32) << 16)
    }

    /// Round-to-nearest-even `f32` -> `i32` clamped to `[-127, 127]` without libdevice `rintf`.
    #[inline(always)]
    fn rint_clamp_i8(x: f32) -> i8 {
        if x >= 127.0 {
            return 127;
        }
        if x <= -127.0 {
            return -127;
        }
        // Magic-number round-to-nearest-even for |x| < 2^23 (safe since |x| < 127).
        let magic = 12_582_912.0_f32; // 1.5 * 2^23
        let rounded = if x >= 0.0 {
            (x + magic) - magic
        } else {
            (x - magic) + magic
        };
        let mut q = rounded as i32;
        if q > 127 {
            q = 127;
        }
        if q < -127 {
            q = -127;
        }
        q as i8
    }

    /// Multi-layer 6D strided identity copy using 32-bit words (exact bitwise fp32).
    /// Params layout (`params: &[i64]`):
    ///   [0]=L, [1]=n_ops, [2]=H_kv, [3]=T_copy, [4]=S, [5]=D, [6]=has_t,
    ///   [7..13]=src_strides[0..6], [13..19]=dst_strides[0..6]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn kv_identity_u32(
        src: &[u32],
        src_slot: &[i64],
        dst_slot: &[i64],
        src_t: &[i64],
        dst_t: &[i64],
        params: &[i64],
        mut dst: DisjointSlice<u32>,
    ) {
        let gid = thread::index_1d().get() as i64;
        let l_dim = params[0];
        let n_ops = params[1];
        let h_dim = params[2];
        let t_copy = params[3];
        let s_dim = params[4];
        let d_dim = params[5];
        let has_t = params[6] != 0;

        let inner = h_dim * t_copy * s_dim * d_dim;
        let total = l_dim * n_ops * inner;
        if gid >= total {
            return;
        }

        let mut rem = gid;
        let d = rem % d_dim;
        rem /= d_dim;
        let s_idx = rem % s_dim;
        rem /= s_dim;
        let t_loc = rem % t_copy;
        rem /= t_copy;
        let h = rem % h_dim;
        rem /= h_dim;
        let op_i = rem % n_ops;
        let l = rem / n_ops;

        let ss = src_slot[op_i as usize];
        let ds = dst_slot[op_i as usize];
        if ss == -1 || ds == -1 {
            return;
        }
        let (st, dt) = if has_t {
            let st_v = src_t[op_i as usize];
            let dt_v = dst_t[op_i as usize];
            if st_v == -1 || dt_v == -1 {
                return;
            }
            (st_v, dt_v)
        } else {
            (t_loc, t_loc)
        };

        let soff = l * params[7]
            + ss * params[8]
            + h * params[9]
            + st * params[10]
            + s_idx * params[11]
            + d * params[12];
        let doff = l * params[13]
            + ds * params[14]
            + h * params[15]
            + dt * params[16]
            + s_idx * params[17]
            + d * params[18];

        let val = src[soff as usize];
        // SAFETY: Caller guarantees pairwise-disjoint destination (dst_slot, dst_t).
        unsafe {
            *dst.get_unchecked_mut(doff as usize) = val;
        }
    }

    /// Multi-layer 6D strided identity copy using 16-bit words (exact bitwise fp16 / bf16).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn kv_identity_u16(
        src: &[u16],
        src_slot: &[i64],
        dst_slot: &[i64],
        src_t: &[i64],
        dst_t: &[i64],
        params: &[i64],
        mut dst: DisjointSlice<u16>,
    ) {
        let gid = thread::index_1d().get() as i64;
        let l_dim = params[0];
        let n_ops = params[1];
        let h_dim = params[2];
        let t_copy = params[3];
        let s_dim = params[4];
        let d_dim = params[5];
        let has_t = params[6] != 0;

        let inner = h_dim * t_copy * s_dim * d_dim;
        let total = l_dim * n_ops * inner;
        if gid >= total {
            return;
        }

        let mut rem = gid;
        let d = rem % d_dim;
        rem /= d_dim;
        let s_idx = rem % s_dim;
        rem /= s_dim;
        let t_loc = rem % t_copy;
        rem /= t_copy;
        let h = rem % h_dim;
        rem /= h_dim;
        let op_i = rem % n_ops;
        let l = rem / n_ops;

        let ss = src_slot[op_i as usize];
        let ds = dst_slot[op_i as usize];
        if ss == -1 || ds == -1 {
            return;
        }
        let (st, dt) = if has_t {
            let st_v = src_t[op_i as usize];
            let dt_v = dst_t[op_i as usize];
            if st_v == -1 || dt_v == -1 {
                return;
            }
            (st_v, dt_v)
        } else {
            (t_loc, t_loc)
        };

        let soff = l * params[7]
            + ss * params[8]
            + h * params[9]
            + st * params[10]
            + s_idx * params[11]
            + d * params[12];
        let doff = l * params[13]
            + ds * params[14]
            + h * params[15]
            + dt * params[16]
            + s_idx * params[17]
            + d * params[18];

        let val = src[soff as usize];
        unsafe {
            *dst.get_unchecked_mut(doff as usize) = val;
        }
    }

    /// Vectorized 128-bit identity copy (`[u32; 4]` = 16 B = 8×fp16/bf16 or 4×fp32).
    /// `params[5]` holds `d_u32 = (D * elem_bytes) / 4`; strides in `params[7..19]` are in `u32` units.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn kv_identity_vec16(
        src: &[u32],
        src_slot: &[i64],
        dst_slot: &[i64],
        src_t: &[i64],
        dst_t: &[i64],
        params: &[i64],
        mut dst: DisjointSlice<u32>,
    ) {
        let gid = thread::index_1d().get() as i64;
        let l_dim = params[0];
        let n_ops = params[1];
        let h_dim = params[2];
        let t_copy = params[3];
        let s_dim = params[4];
        let d_u32 = params[5]; // D * elem_bytes / 4 (must be multiple of 4)
        let has_t = params[6] != 0;

        let d_vec = d_u32 / 4;
        let total = l_dim * n_ops * h_dim * t_copy * s_dim * d_vec;
        if gid >= total {
            return;
        }

        let mut rem = gid;
        let dv = rem % d_vec;
        rem /= d_vec;
        let s_idx = rem % s_dim;
        rem /= s_dim;
        let t_loc = rem % t_copy;
        rem /= t_copy;
        let h = rem % h_dim;
        rem /= h_dim;
        let op_i = rem % n_ops;
        let l = rem / n_ops;

        let ss = src_slot[op_i as usize];
        let ds = dst_slot[op_i as usize];
        if ss == -1 || ds == -1 {
            return;
        }
        let (st, dt) = if has_t {
            let st_v = src_t[op_i as usize];
            let dt_v = dst_t[op_i as usize];
            if st_v == -1 || dt_v == -1 {
                return;
            }
            (st_v, dt_v)
        } else {
            (t_loc, t_loc)
        };

        let soff_base = (l * params[7]
            + ss * params[8]
            + h * params[9]
            + st * params[10]
            + s_idx * params[11]
            + dv * 4) as usize;
        let doff_base = (l * params[13]
            + ds * params[14]
            + h * params[15]
            + dt * params[16]
            + s_idx * params[17]
            + dv * 4) as usize;

        let v0 = src[soff_base];
        let v1 = src[soff_base + 1];
        let v2 = src[soff_base + 2];
        let v3 = src[soff_base + 3];
        unsafe {
            *dst.get_unchecked_mut(doff_base) = v0;
            *dst.get_unchecked_mut(doff_base + 1) = v1;
            *dst.get_unchecked_mut(doff_base + 2) = v2;
            *dst.get_unchecked_mut(doff_base + 3) = v3;
        }
    }

    /// Multi-layer **pointer-table** variant of `kv_identity_vec16`: layer `l`'s
    /// base address comes from `src_ptrs[l]` / `dst_ptrs[l]` (device `i64`
    /// arrays of raw addresses), enabling `L` independent buffers in one launch
    /// (matches `.cu` `USE_PTRS=true` / `kv_slot_gather_scatter_ptrs`).
    ///
    /// `params`: [0]=L, [1]=n_ops, [2]=H_kv, [3]=T_copy, [4]=S, [5]=d_u32,
    /// [6]=has_t, [7..13]=src_strides (u32 units, [0] unused), [13..19]=dst_strides.
    ///
    /// SAFETY contract: caller guarantees every `src_ptrs[l]`/`dst_ptrs[l]` is a
    /// valid, 16-byte-aligned device address and all active destinations are
    /// pairwise disjoint.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn kv_identity_vec16_ptrs(
        src_ptrs: &[i64],
        dst_ptrs: &[i64],
        src_slot: &[i64],
        dst_slot: &[i64],
        src_t: &[i64],
        dst_t: &[i64],
        params: &[i64],
    ) {
        let gid = thread::index_1d().get() as i64;
        let l_dim = params[0];
        let n_ops = params[1];
        let h_dim = params[2];
        let t_copy = params[3];
        let s_dim = params[4];
        let d_u32 = params[5];
        let has_t = params[6] != 0;

        let d_vec = d_u32 / 4;
        let total = l_dim * n_ops * h_dim * t_copy * s_dim * d_vec;
        if gid >= total {
            return;
        }

        let mut rem = gid;
        let dv = rem % d_vec;
        rem /= d_vec;
        let s_idx = rem % s_dim;
        rem /= s_dim;
        let t_loc = rem % t_copy;
        rem /= t_copy;
        let h = rem % h_dim;
        rem /= h_dim;
        let op_i = rem % n_ops;
        let l = rem / n_ops;

        let ss = src_slot[op_i as usize];
        let ds = dst_slot[op_i as usize];
        if ss == -1 || ds == -1 {
            return;
        }
        let (st, dt) = if has_t {
            let st_v = src_t[op_i as usize];
            let dt_v = dst_t[op_i as usize];
            if st_v == -1 || dt_v == -1 {
                return;
            }
            (st_v, dt_v)
        } else {
            (t_loc, t_loc)
        };

        let soff_base = ss * params[8]
            + h * params[9]
            + st * params[10]
            + s_idx * params[11]
            + dv * 4;
        let doff_base = ds * params[14]
            + h * params[15]
            + dt * params[16]
            + s_idx * params[17]
            + dv * 4;

        unsafe {
            let sp = (src_ptrs[l as usize] as usize + (soff_base * 4) as usize) as *const u32;
            let dp = (dst_ptrs[l as usize] as usize + (doff_base * 4) as usize) as *mut u32;
            *dp = *sp;
            *dp.add(1) = *sp.add(1);
            *dp.add(2) = *sp.add(2);
            *dp.add(3) = *sp.add(3);
        }
    }

    /// Device index validator (per-op flags to `errs[i]`; host ORs the vector).
    /// Checks: `< -1` (ERR_NEG_INDEX), `>= extent` (ERR_OOB_INDEX),
    /// duplicate active `(dst_slot, dst_t)` (ERR_DUP_DST), optional same-slot
    /// r/w overlap when `check_alias` (ERR_ALIAS_RW). O(n_ops^2) pairwise —
    /// bounded to `n_ops <= 8192` by host launch policy (same as `.cu`).
    /// `params`: [0]=n_ops, [1]=n_src_slots, [2]=n_dst_slots, [3]=t_src,
    ///           [4]=t_dst, [5]=has_t, [6]=check_alias
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn kv_validate_indices(
        src_slot: &[i64],
        dst_slot: &[i64],
        src_t: &[i64],
        dst_t: &[i64],
        params: &[i64],
        mut errs: DisjointSlice<i32>,
    ) {
        let i = thread::index_1d().get() as i64;
        let n_ops = params[0];
        let n_src_slots = params[1];
        let n_dst_slots = params[2];
        let t_src = params[3];
        let t_dst = params[4];
        let has_t = params[5] != 0;
        let check_alias = params[6] != 0;
        if i >= n_ops {
            return;
        }

        let ss = src_slot[i as usize];
        let ds = dst_slot[i as usize];
        let st = if has_t { src_t[i as usize] } else { 0 };
        let dt = if has_t { dst_t[i as usize] } else { 0 };

        let mut flags: i32 = 0;
        if ss < -1 || ds < -1 || (has_t && (st < -1 || dt < -1)) {
            flags |= ERR_NEG_INDEX;
        }
        if ss >= n_src_slots || ds >= n_dst_slots || (has_t && (st >= t_src || dt >= t_dst)) {
            flags |= ERR_OOB_INDEX;
        }
        if flags != 0 {
            unsafe {
                *errs.get_unchecked_mut(i as usize) = flags;
            }
            return;
        }

        let active_i = if has_t {
            ss != -1 && ds != -1 && st != -1 && dt != -1
        } else {
            ss != -1 && ds != -1
        };
        if !active_i {
            unsafe {
                *errs.get_unchecked_mut(i as usize) = 0;
            }
            return;
        }

        let mut j: i64 = 0;
        while j < n_ops {
            if j != i {
                let ss_j = src_slot[j as usize];
                let ds_j = dst_slot[j as usize];
                let st_j = if has_t { src_t[j as usize] } else { 0 };
                let dt_j = if has_t { dst_t[j as usize] } else { 0 };
                let active_j = if has_t {
                    ss_j >= 0 && ds_j >= 0 && st_j >= 0 && dt_j >= 0
                        && ss_j < n_src_slots && ds_j < n_dst_slots
                        && st_j < t_src && dt_j < t_dst
                } else {
                    ss_j >= 0 && ds_j >= 0 && ss_j < n_src_slots && ds_j < n_dst_slots
                };
                if active_j {
                    if j > i && ds == ds_j && (!has_t || dt == dt_j) {
                        flags |= ERR_DUP_DST;
                    }
                    if check_alias && ss_j == ds && (!has_t || st_j == dt) {
                        flags |= ERR_ALIAS_RW;
                    }
                }
            }
            j += 1;
        }
        if check_alias && ss == ds && (!has_t || st == dt) {
            flags |= ERR_ALIAS_RW;
        }
        unsafe {
            *errs.get_unchecked_mut(i as usize) = flags;
        }
    }

    /// Warp-per-group symmetric int8 quantization (`quant_i8_sym`) for `u16`
    /// (`fp16` / `bf16`) inputs. One warp per group; all 32 lanes share the same
    /// (l, op_i, h, t, s, g) so sentinel `-1` early exit is warp-uniform
    /// (synccheck clean).
    ///
    /// `params`: [0]=L, [1]=n_ops, [2]=H_kv, [3]=T_copy, [4]=S, [5]=group_size,
    ///           [6]=has_t, [7]=n_groups, [8]=is_bf16, [9]=strict_finite,
    ///           [10..16]=src_strides, [16..22]=dst_strides, [22..28]=scale_strides
    /// `err_flag`: len>=1; on `strict_finite` non-finite group, lane 0 writes
    ///             `ERR_NON_FINITE` (monotone constant write, no atomics needed).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn kv_quant_i8_sym_u16_warp(
        src: &[u16],
        src_slot: &[i64],
        dst_slot: &[i64],
        src_t: &[i64],
        dst_t: &[i64],
        params: &[i64],
        mut dst_q: DisjointSlice<i8>,
        mut dst_scales: DisjointSlice<f32>,
        mut err_flag: DisjointSlice<i32>,
    ) {
        let gid_thread = thread::index_1d().get() as i64;
        let lane = warp::lane_id();
        let warp_global = gid_thread / 32;

        let l_dim = params[0];
        let n_ops = params[1];
        let h_dim = params[2];
        let t_copy = params[3];
        let s_dim = params[4];
        let group_size = params[5];
        let has_t = params[6] != 0;
        let n_groups = params[7];
        let is_bf16 = params[8] != 0;
        let strict_finite = params[9] != 0;

        let total_groups = l_dim * n_ops * h_dim * t_copy * s_dim * n_groups;
        if warp_global >= total_groups {
            return;
        }

        let mut rem = warp_global;
        let g = rem % n_groups;
        rem /= n_groups;
        let s_idx = rem % s_dim;
        rem /= s_dim;
        let t_loc = rem % t_copy;
        rem /= t_copy;
        let h = rem % h_dim;
        rem /= h_dim;
        let op_i = rem % n_ops;
        let l = rem / n_ops;

        // Uniform across all 32 lanes of the warp -> synccheck clean!
        let ss = src_slot[op_i as usize];
        let ds = dst_slot[op_i as usize];
        if ss == -1 || ds == -1 {
            return;
        }
        let (st, dt) = if has_t {
            let st_v = src_t[op_i as usize];
            let dt_v = dst_t[op_i as usize];
            if st_v == -1 || dt_v == -1 {
                return;
            }
            (st_v, dt_v)
        } else {
            (t_loc, t_loc)
        };

        let s_row = l * params[10] + ss * params[11] + h * params[12] + st * params[13] + s_idx * params[14];
        let s_d_st = params[15];
        let d_row = l * params[16] + ds * params[17] + h * params[18] + dt * params[19] + s_idx * params[20];
        let d_d_st = params[21];
        let sc_off = l * params[22]
            + ds * params[23]
            + h * params[24]
            + dt * params[25]
            + s_idx * params[26]
            + g * params[27];
        let d0 = g * group_size;

        let mut local_max: f32 = 0.0;
        let mut local_nan = false;
        let mut local_inf = false;

        let mut j = lane as i64;
        while j < group_size {
            let d = d0 + j;
            let bits = src[(s_row + d * s_d_st) as usize];
            let x = if is_bf16 {
                bf16_bits_to_f32(bits)
            } else {
                f16_bits_to_f32(bits)
            };
            if x.is_nan() {
                local_nan = true;
            } else if x.is_infinite() {
                local_inf = true;
            } else {
                let ax = if x < 0.0 { -x } else { x };
                if ax > local_max {
                    local_max = ax;
                }
            }
            j += 32;
        }

        let mask = 0xffff_ffff_u32;
        let has_nan = warp::any_sync(mask, local_nan);
        let has_inf = warp::any_sync(mask, local_inf);

        if has_nan || has_inf {
            if lane == 0 {
                if strict_finite {
                    unsafe {
                        *err_flag.get_unchecked_mut(0) = ERR_NON_FINITE;
                    }
                }
                let sc = if has_nan {
                    f32::from_bits(0x7fc0_0000)
                } else {
                    f32::from_bits(0x7f80_0000)
                };
                unsafe {
                    *dst_scales.get_unchecked_mut(sc_off as usize) = sc;
                }
            }
            let mut j2 = lane as i64;
            while j2 < group_size {
                let d = d0 + j2;
                let mut q: i8 = 0;
                if !has_nan {
                    let bits = src[(s_row + d * s_d_st) as usize];
                    let x = if is_bf16 {
                        bf16_bits_to_f32(bits)
                    } else {
                        f16_bits_to_f32(bits)
                    };
                    if x.is_infinite() {
                        q = if x > 0.0 { 127 } else { -127 };
                    }
                }
                unsafe {
                    *dst_q.get_unchecked_mut((d_row + d * d_d_st) as usize) = q;
                }
                j2 += 32;
            }
            return;
        }

        let mut offset = 16_u32;
        while offset > 0 {
            let other = warp::shuffle_xor_f32_sync(mask, local_max, offset);
            if other > local_max {
                local_max = other;
            }
            offset >>= 1;
        }

        let scale = if local_max > 0.0 {
            local_max / 127.0
        } else {
            1.0
        };
        if lane == 0 {
            unsafe {
                *dst_scales.get_unchecked_mut(sc_off as usize) = scale;
            }
        }
        let inv_scale = 1.0 / scale;

        let mut j2 = lane as i64;
        while j2 < group_size {
            let d = d0 + j2;
            let bits = src[(s_row + d * s_d_st) as usize];
            let x = if is_bf16 {
                bf16_bits_to_f32(bits)
            } else {
                f16_bits_to_f32(bits)
            };
            let q = rint_clamp_i8(x * inv_scale);
            unsafe {
                *dst_q.get_unchecked_mut((d_row + d * d_d_st) as usize) = q;
            }
            j2 += 32;
        }
    }

    /// Small-group `quant_i8_sym` (`group_size < 32`): one thread per group,
    /// scalar `absmax` loop. Same params layout as `kv_quant_i8_sym_u16_warp`.
    /// Deterministic (no shared state), synccheck-trivially-clean.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn kv_quant_i8_sym_u16_small_group(
        src: &[u16],
        src_slot: &[i64],
        dst_slot: &[i64],
        src_t: &[i64],
        dst_t: &[i64],
        params: &[i64],
        mut dst_q: DisjointSlice<i8>,
        mut dst_scales: DisjointSlice<f32>,
        mut err_flag: DisjointSlice<i32>,
    ) {
        let gi = thread::index_1d().get() as i64;

        let l_dim = params[0];
        let n_ops = params[1];
        let h_dim = params[2];
        let t_copy = params[3];
        let s_dim = params[4];
        let group_size = params[5];
        let has_t = params[6] != 0;
        let n_groups = params[7];
        let is_bf16 = params[8] != 0;
        let strict_finite = params[9] != 0;

        let total_groups = l_dim * n_ops * h_dim * t_copy * s_dim * n_groups;
        if gi >= total_groups {
            return;
        }

        let mut rem = gi;
        let g = rem % n_groups;
        rem /= n_groups;
        let s_idx = rem % s_dim;
        rem /= s_dim;
        let t_loc = rem % t_copy;
        rem /= t_copy;
        let h = rem % h_dim;
        rem /= h_dim;
        let op_i = rem % n_ops;
        let l = rem / n_ops;

        let ss = src_slot[op_i as usize];
        let ds = dst_slot[op_i as usize];
        if ss == -1 || ds == -1 {
            return;
        }
        let (st, dt) = if has_t {
            let st_v = src_t[op_i as usize];
            let dt_v = dst_t[op_i as usize];
            if st_v == -1 || dt_v == -1 {
                return;
            }
            (st_v, dt_v)
        } else {
            (t_loc, t_loc)
        };

        let s_row = l * params[10] + ss * params[11] + h * params[12] + st * params[13] + s_idx * params[14];
        let s_d_st = params[15];
        let d_row = l * params[16] + ds * params[17] + h * params[18] + dt * params[19] + s_idx * params[20];
        let d_d_st = params[21];
        let sc_off = l * params[22]
            + ds * params[23]
            + h * params[24]
            + dt * params[25]
            + s_idx * params[26]
            + g * params[27];
        let d0 = g * group_size;

        let mut absmax: f32 = 0.0;
        let mut has_nan = false;
        let mut has_inf = false;
        let mut j: i64 = 0;
        while j < group_size {
            let bits = src[(s_row + (d0 + j) * s_d_st) as usize];
            let x = if is_bf16 {
                bf16_bits_to_f32(bits)
            } else {
                f16_bits_to_f32(bits)
            };
            if x.is_nan() {
                has_nan = true;
            } else if x.is_infinite() {
                has_inf = true;
            } else {
                let ax = if x < 0.0 { -x } else { x };
                if ax > absmax {
                    absmax = ax;
                }
            }
            j += 1;
        }

        if has_nan || has_inf {
            if strict_finite {
                unsafe {
                    *err_flag.get_unchecked_mut(0) = ERR_NON_FINITE;
                }
            }
            let sc = if has_nan {
                f32::from_bits(0x7fc0_0000)
            } else {
                f32::from_bits(0x7f80_0000)
            };
            unsafe {
                *dst_scales.get_unchecked_mut(sc_off as usize) = sc;
            }
            let mut j2: i64 = 0;
            while j2 < group_size {
                let mut q: i8 = 0;
                if !has_nan {
                    let bits = src[(s_row + (d0 + j2) * s_d_st) as usize];
                    let x = if is_bf16 {
                        bf16_bits_to_f32(bits)
                    } else {
                        f16_bits_to_f32(bits)
                    };
                    if x.is_infinite() {
                        q = if x > 0.0 { 127 } else { -127 };
                    }
                }
                unsafe {
                    *dst_q.get_unchecked_mut((d_row + (d0 + j2) * d_d_st) as usize) = q;
                }
                j2 += 1;
            }
            return;
        }

        let scale = if absmax > 0.0 { absmax / 127.0 } else { 1.0 };
        unsafe {
            *dst_scales.get_unchecked_mut(sc_off as usize) = scale;
        }
        let inv_scale = 1.0 / scale;
        let mut j2: i64 = 0;
        while j2 < group_size {
            let bits = src[(s_row + (d0 + j2) * s_d_st) as usize];
            let x = if is_bf16 {
                bf16_bits_to_f32(bits)
            } else {
                f16_bits_to_f32(bits)
            };
            let q = rint_clamp_i8(x * inv_scale);
            unsafe {
                *dst_q.get_unchecked_mut((d_row + (d0 + j2) * d_d_st) as usize) = q;
            }
            j2 += 1;
        }
    }

    /// Scalar `dequant_i8_sym` -> fp16/bf16 (`u16` bitwise out).
    /// `x_hat = cast_dst(f32(q_d) * scale_g)`.
    /// `params`: [0]=L, [1]=n_ops, [2]=H_kv, [3]=T_copy, [4]=S, [5]=D,
    ///           [6]=has_t, [7]=group_size, [8]=is_bf16,
    ///           [9..15]=src_strides(i8 elems), [15..21]=dst_strides(u16 elems),
    ///           [21..27]=scale_strides(f32 elems)
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn kv_dequant_i8_sym_u16(
        src: &[i8],
        src_scales: &[f32],
        src_slot: &[i64],
        dst_slot: &[i64],
        src_t: &[i64],
        dst_t: &[i64],
        params: &[i64],
        mut dst: DisjointSlice<u16>,
    ) {
        let gid = thread::index_1d().get() as i64;
        let l_dim = params[0];
        let n_ops = params[1];
        let h_dim = params[2];
        let t_copy = params[3];
        let s_dim = params[4];
        let d_dim = params[5];
        let has_t = params[6] != 0;
        let group_size = params[7];
        let is_bf16 = params[8] != 0;

        let total = l_dim * n_ops * h_dim * t_copy * s_dim * d_dim;
        if gid >= total {
            return;
        }

        let mut rem = gid;
        let d = rem % d_dim;
        rem /= d_dim;
        let s_idx = rem % s_dim;
        rem /= s_dim;
        let t_loc = rem % t_copy;
        rem /= t_copy;
        let h = rem % h_dim;
        rem /= h_dim;
        let op_i = rem % n_ops;
        let l = rem / n_ops;

        let ss = src_slot[op_i as usize];
        let ds = dst_slot[op_i as usize];
        if ss == -1 || ds == -1 {
            return;
        }
        let (st, dt) = if has_t {
            let st_v = src_t[op_i as usize];
            let dt_v = dst_t[op_i as usize];
            if st_v == -1 || dt_v == -1 {
                return;
            }
            (st_v, dt_v)
        } else {
            (t_loc, t_loc)
        };

        let g = d / group_size;
        let soff = l * params[9] + ss * params[10] + h * params[11] + st * params[12] + s_idx * params[13] + d * params[14];
        let doff = l * params[15] + ds * params[16] + h * params[17] + dt * params[18] + s_idx * params[19] + d * params[20];
        let sc_off = l * params[21] + ss * params[22] + h * params[23] + st * params[24] + s_idx * params[25] + g * params[26];

        let val = (src[soff as usize] as f32) * src_scales[sc_off as usize];
        let bits = if is_bf16 {
            f32_to_bf16_bits(val)
        } else {
            f32_to_f16_bits(val)
        };
        unsafe {
            *dst.get_unchecked_mut(doff as usize) = bits;
        }
    }

    /// Scalar `dequant_i8_sym` -> fp32. Same `params` layout as the u16 variant
    /// ([8]=is_bf16 unused; dst strides in f32 elems).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn kv_dequant_i8_sym_f32(
        src: &[i8],
        src_scales: &[f32],
        src_slot: &[i64],
        dst_slot: &[i64],
        src_t: &[i64],
        dst_t: &[i64],
        params: &[i64],
        mut dst: DisjointSlice<f32>,
    ) {
        let gid = thread::index_1d().get() as i64;
        let l_dim = params[0];
        let n_ops = params[1];
        let h_dim = params[2];
        let t_copy = params[3];
        let s_dim = params[4];
        let d_dim = params[5];
        let has_t = params[6] != 0;
        let group_size = params[7];

        let total = l_dim * n_ops * h_dim * t_copy * s_dim * d_dim;
        if gid >= total {
            return;
        }

        let mut rem = gid;
        let d = rem % d_dim;
        rem /= d_dim;
        let s_idx = rem % s_dim;
        rem /= s_dim;
        let t_loc = rem % t_copy;
        rem /= t_copy;
        let h = rem % h_dim;
        rem /= h_dim;
        let op_i = rem % n_ops;
        let l = rem / n_ops;

        let ss = src_slot[op_i as usize];
        let ds = dst_slot[op_i as usize];
        if ss == -1 || ds == -1 {
            return;
        }
        let (st, dt) = if has_t {
            let st_v = src_t[op_i as usize];
            let dt_v = dst_t[op_i as usize];
            if st_v == -1 || dt_v == -1 {
                return;
            }
            (st_v, dt_v)
        } else {
            (t_loc, t_loc)
        };

        let g = d / group_size;
        let soff = l * params[9] + ss * params[10] + h * params[11] + st * params[12] + s_idx * params[13] + d * params[14];
        let doff = l * params[15] + ds * params[16] + h * params[17] + dt * params[18] + s_idx * params[19] + d * params[20];
        let sc_off = l * params[21] + ss * params[22] + h * params[23] + st * params[24] + s_idx * params[25] + g * params[26];

        let val = (src[soff as usize] as f32) * src_scales[sc_off as usize];
        unsafe {
            *dst.get_unchecked_mut(doff as usize) = val;
        }
    }

    /// Vectorized `dequant_i8_sym`: one thread loads **16 int8** (as `4×u32`)
    /// and writes **16 fp16/bf16** (as `8×u32` = 32 B) — mirrors
    /// `k_dequant_i8_sym_vec16` in the `.cu` (the ~6.1x / 238 GB/s GB10 path).
    ///
    /// Requires (validated host-side): `D % 16 == 0`, `group_size % 16 == 0`,
    /// `stride(-1) == 1` for src/dst/scales, and all row base byte-offsets
    /// divisible by 16 (src int8) / 4 (scales) — contiguous layouts qualify.
    ///
    /// `params`: [0]=L, [1]=n_ops, [2]=H_kv, [3]=T_copy, [4]=S, [5]=D (elems),
    ///           [6]=has_t, [7]=group_size, [8]=is_bf16,
    ///           [9..15]=src_strides (i8 elems), [15..21]=dst_strides (u16 elems),
    ///           [21..27]=scale_strides (f32 elems)
    /// `src` is viewed as `&[u32]` (4 int8 per word); `dst` as `u32` words
    /// (2 fp16/bf16 per word).
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn kv_dequant_i8_sym_u16_vec16(
        src: &[u32],
        src_scales: &[f32],
        src_slot: &[i64],
        dst_slot: &[i64],
        src_t: &[i64],
        dst_t: &[i64],
        params: &[i64],
        mut dst: DisjointSlice<u32>,
    ) {
        let gid = thread::index_1d().get() as i64;
        let l_dim = params[0];
        let n_ops = params[1];
        let h_dim = params[2];
        let t_copy = params[3];
        let s_dim = params[4];
        let d_dim = params[5];
        let has_t = params[6] != 0;
        let group_size = params[7];
        let is_bf16 = params[8] != 0;

        let d_vec = d_dim / 16;
        let total = l_dim * n_ops * h_dim * t_copy * s_dim * d_vec;
        if gid >= total {
            return;
        }

        let mut rem = gid;
        let dv = rem % d_vec;
        rem /= d_vec;
        let s_idx = rem % s_dim;
        rem /= s_dim;
        let t_loc = rem % t_copy;
        rem /= t_copy;
        let h = rem % h_dim;
        rem /= h_dim;
        let op_i = rem % n_ops;
        let l = rem / n_ops;

        let ss = src_slot[op_i as usize];
        let ds = dst_slot[op_i as usize];
        if ss == -1 || ds == -1 {
            return;
        }
        let (st, dt) = if has_t {
            let st_v = src_t[op_i as usize];
            let dt_v = dst_t[op_i as usize];
            if st_v == -1 || dt_v == -1 {
                return;
            }
            (st_v, dt_v)
        } else {
            (t_loc, t_loc)
        };

        let d0 = dv * 16;
        let g = d0 / group_size;
        // Byte offsets -> u32 word indices (host guarantees 16B alignment).
        let soff_w = (l * params[9] + ss * params[10] + h * params[11] + st * params[12] + s_idx * params[13] + d0 * params[14]) >> 2;
        let doff_w = (l * params[15] + ds * params[16] + h * params[17] + dt * params[18] + s_idx * params[19] + d0 * params[20]) >> 1;
        let sc_off = l * params[21] + ss * params[22] + h * params[23] + st * params[24] + s_idx * params[25] + g * params[26];

        let scale = src_scales[sc_off as usize];

        let mut out = [0_u32; 8];
        let mut w_i = 0_usize;
        while w_i < 4 {
            let w4 = src[(soff_w + w_i as i64) as usize];
            let q0 = (w4 & 0xff) as u8;
            let q1 = ((w4 >> 8) & 0xff) as u8;
            let q2 = ((w4 >> 16) & 0xff) as u8;
            let q3 = (w4 >> 24) as u8;
            let f0 = (q0 as i8) as f32 * scale;
            let f1 = (q1 as i8) as f32 * scale;
            let f2 = (q2 as i8) as f32 * scale;
            let f3 = (q3 as i8) as f32 * scale;
            if is_bf16 {
                out[2 * w_i] = pack_bf16x2(f0, f1);
                out[2 * w_i + 1] = pack_bf16x2(f2, f3);
            } else {
                out[2 * w_i] = pack_f16x2(f0, f1);
                out[2 * w_i + 1] = pack_f16x2(f2, f3);
            }
            w_i += 1;
        }

        unsafe {
            let base = doff_w as usize;
            *dst.get_unchecked_mut(base) = out[0];
            *dst.get_unchecked_mut(base + 1) = out[1];
            *dst.get_unchecked_mut(base + 2) = out[2];
            *dst.get_unchecked_mut(base + 3) = out[3];
            *dst.get_unchecked_mut(base + 4) = out[4];
            *dst.get_unchecked_mut(base + 5) = out[5];
            *dst.get_unchecked_mut(base + 6) = out[6];
            *dst.get_unchecked_mut(base + 7) = out[7];
        }
    }
}

fn contig_strides_6d(shape: [i64; 6]) -> [i64; 6] {
    let mut st = [1_i64; 6];
    for i in (0..5).rev() {
        st[i] = st[i + 1] * shape[i + 1];
    }
    st
}

// ---------------------------------------------------------------------------
// Host-side API
// ---------------------------------------------------------------------------

/// Host-side index validation (same semantics as `kv_validate_indices` kernel /
/// `k_validate_indices` in the `.cu`). Returns OR'd flags bitmask.
/// Intended for `validate_disjoint=True` host mode when a device pass is not
/// wanted, and as the selftest's reference for the device validator.
pub fn validate_indices_host(
    src_slot: &[i64],
    dst_slot: &[i64],
    src_t: Option<&[i64]>,
    dst_t: Option<&[i64]>,
    n_src_slots: i64,
    n_dst_slots: i64,
    t_src: i64,
    t_dst: i64,
    check_alias: bool,
) -> i32 {
    let has_t = src_t.is_some() && dst_t.is_some();
    let n_ops = src_slot.len();
    let mut flags = 0_i32;
    let active = |i: usize| -> bool {
        let ss = src_slot[i];
        let ds = dst_slot[i];
        if ss < -1 || ds < -1 || ss >= n_src_slots || ds >= n_dst_slots {
            return false;
        }
        if has_t {
            let st = src_t.unwrap()[i];
            let dt = dst_t.unwrap()[i];
            st >= 0 && dt >= 0 && st < t_src && dt < t_dst
        } else {
            true
        }
    };
    for i in 0..n_ops {
        let ss = src_slot[i];
        let ds = dst_slot[i];
        let (st, dt) = if has_t {
            (src_t.unwrap()[i], dst_t.unwrap()[i])
        } else {
            (0, 0)
        };
        if ss < -1 || ds < -1 || (has_t && (st < -1 || dt < -1)) {
            flags |= ERR_NEG_INDEX;
        }
        if ss >= n_src_slots || ds >= n_dst_slots || (has_t && (st >= t_src || dt >= t_dst)) {
            flags |= ERR_OOB_INDEX;
        }
        if !active(i) {
            continue;
        }
        for j in 0..n_ops {
            if j == i || !active(j) {
                continue;
            }
            let ds_j = dst_slot[j];
            if j > i && ds == ds_j {
                if has_t {
                    if dt == dst_t.unwrap()[j] {
                        flags |= ERR_DUP_DST;
                    }
                } else {
                    flags |= ERR_DUP_DST;
                }
            }
            if check_alias && src_slot[j] == ds {
                if has_t {
                    if src_t.unwrap()[j] == dt {
                        flags |= ERR_ALIAS_RW;
                    }
                } else {
                    flags |= ERR_ALIAS_RW;
                }
            }
        }
        if check_alias && ss == ds && (!has_t || st == dt) {
            flags |= ERR_ALIAS_RW;
        }
    }
    flags
}

/// Deterministic host-side backward for `identity` mode: inverse scatter-add.
/// For each active op, adds `dst_grad[dst coords]` into `src_grad[src coords]`
/// accumulated in fp64 over the flattened `[L, N, H, T, S, D]` contiguous
/// buffers. Because active destinations are pairwise disjoint, each dst_grad
/// element is read exactly once; multiple ops sharing a src slot accumulate in
/// fixed op-index order -> bit-deterministic.
///
/// NOTE: device-side autograd is forward-only in v0.1.1; this host routine is
/// the documented deterministic backward (spec §7.5).
pub fn identity_backward_host_f64(
    dst_grad: &[f64],
    src_slot: &[i64],
    dst_slot: &[i64],
    src_t: Option<&[i64]>,
    dst_t: Option<&[i64]>,
    l: i64,
    h: i64,
    t_copy: i64,
    s: i64,
    d: i64,
    src_strides: &[i64; 6],
    dst_strides: &[i64; 6],
) -> Vec<f64> {
    let has_t = src_t.is_some() && dst_t.is_some();
    let mut src_grad = vec![0.0_f64; dst_grad.len().max(1)];
    for (op_i, (&ss, &ds)) in src_slot.iter().zip(dst_slot.iter()).enumerate() {
        if ss == -1 || ds == -1 {
            continue;
        }
        let (stv, dtv) = if has_t {
            let stv = src_t.unwrap()[op_i];
            let dtv = dst_t.unwrap()[op_i];
            if stv == -1 || dtv == -1 {
                continue;
            }
            (stv, dtv)
        } else {
            (-2, -2)
        };
        for li in 0..l {
            for hi in 0..h {
                for ti in 0..t_copy {
                    let (st_i, dt_i) = if has_t { (stv, dtv) } else { (ti, ti) };
                    for si in 0..s {
                        let srow = li * src_strides[0]
                            + ss * src_strides[1]
                            + hi * src_strides[2]
                            + st_i * src_strides[3]
                            + si * src_strides[4];
                        let drow = li * dst_strides[0]
                            + ds * dst_strides[1]
                            + hi * dst_strides[2]
                            + dt_i * dst_strides[3]
                            + si * dst_strides[4];
                        for di in 0..d {
                            let soff = (srow + di * src_strides[5]) as usize;
                            let doff = (drow + di * dst_strides[5]) as usize;
                            if doff < dst_grad.len() && soff < src_grad.len() {
                                src_grad[soff] += dst_grad[doff];
                            }
                        }
                    }
                }
            }
        }
    }
    src_grad
}

// ---------------------------------------------------------------------------
// Self-test / micro-benchmark binary entry point.
// ---------------------------------------------------------------------------

pub fn selftest() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    // SAFETY: owns the embedded device module generated from `mod kernels`.
    let module = unsafe { kernels::load(&ctx)? };

    // -----------------------------------------------------------------------
    // Test 1: Multi-layer 6D identity (u32 exact bitwise fp32, incl. -0.0, Inf, NaN, -1 sentinels)
    // -----------------------------------------------------------------------
    let l = 4_i64;
    let n_src = 4_i64;
    let n_dst = 6_i64;
    let h = 2_i64;
    let t = 3_i64;
    let s = 7_i64;
    let d = 16_i64;
    let src_shape = [l, n_src, h, t, s, d];
    let dst_shape = [l, n_dst, h, t, s, d];
    let src_st = contig_strides_6d(src_shape);
    let dst_st = contig_strides_6d(dst_shape);
    let src_len = (l * n_src * h * t * s * d) as usize;
    let dst_len = (l * n_dst * h * t * s * d) as usize;

    let mut src_u32: Vec<u32> = (0..src_len)
        .map(|i| (((i as f32) * 0.013) - 1.5).to_bits())
        .collect();
    src_u32[0] = (-0.0_f32).to_bits();
    src_u32[1] = f32::INFINITY.to_bits();
    src_u32[2] = f32::NEG_INFINITY.to_bits();
    src_u32[3] = 0x7fc0_1234; // NaN payload preservation
    let dst_init_u32 = vec![99.0_f32.to_bits(); dst_len];

    let src_slot_h = vec![0_i64, 3, -1, 1];
    let dst_slot_h = vec![5_i64, 2, 1, 0];
    let src_t_h = vec![0_i64, 2, 1, 1];
    let dst_t_h = vec![2_i64, 0, 0, 1];
    let n_ops = src_slot_h.len() as i64;

    let mut params_id = vec![l, n_ops, h, 1, s, d, 1];
    params_id.extend_from_slice(&src_st);
    params_id.extend_from_slice(&dst_st);

    let d_src = DeviceBuffer::from_host(&stream, &src_u32)?;
    let d_ss = DeviceBuffer::from_host(&stream, &src_slot_h)?;
    let d_ds = DeviceBuffer::from_host(&stream, &dst_slot_h)?;
    let d_st = DeviceBuffer::from_host(&stream, &src_t_h)?;
    let d_dt = DeviceBuffer::from_host(&stream, &dst_t_h)?;
    let d_p = DeviceBuffer::from_host(&stream, &params_id)?;
    let mut d_dst = DeviceBuffer::from_host(&stream, &dst_init_u32)?;

    let total_id = (l * n_ops * h * 1 * s * d) as u32;
    let prep_id = module.prepare_kv_identity_u32(LaunchConfig1D::new(total_id.div_ceil(256), 256, 0))?;
    module.kv_identity_u32(&stream, &prep_id, &d_src, &d_ss, &d_ds, &d_st, &d_dt, &d_p, &mut d_dst)?;
    let out_u32 = d_dst.to_host_vec(&stream)?;

    let mut id_err = 0_usize;
    for op_i in 0..n_ops as usize {
        if src_slot_h[op_i] == -1 || dst_slot_h[op_i] == -1 {
            continue;
        }
        for li in 0..l {
            for hi in 0..h {
                for si in 0..s {
                    for di in 0..d {
                        let soff = (li * src_st[0] + src_slot_h[op_i] * src_st[1] + hi * src_st[2] + src_t_h[op_i] * src_st[3] + si * src_st[4] + di) as usize;
                        let doff = (li * dst_st[0] + dst_slot_h[op_i] * dst_st[1] + hi * dst_st[2] + dst_t_h[op_i] * dst_st[3] + si * dst_st[4] + di) as usize;
                        if out_u32[doff] != src_u32[soff] {
                            id_err += 1;
                        }
                    }
                }
            }
        }
    }
    // Check untouched sentinel dst slot 1 stayed 99.0
    for li in 0..l {
        for hi in 0..h {
            for ti in 0..t {
                for si in 0..s {
                    for di in 0..d {
                        let doff = (li * dst_st[0] + 1 * dst_st[1] + hi * dst_st[2] + ti * dst_st[3] + si * dst_st[4] + di) as usize;
                        if out_u32[doff] != 99.0_f32.to_bits() {
                            id_err += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(id_err, 0, "kv_identity_u32 mismatches: {id_err}");

    // -----------------------------------------------------------------------
    // Test 2: Vectorized 128-bit identity (kv_identity_vec16) + 16-bit fp16/bf16 bitwise
    // -----------------------------------------------------------------------
    let d_u32_vec = d; // 16 u32s = 4 vec16s
    let mut params_v = vec![l, n_ops, h, 1, s, d_u32_vec, 1];
    params_v.extend_from_slice(&src_st);
    params_v.extend_from_slice(&dst_st);
    let d_pv = DeviceBuffer::from_host(&stream, &params_v)?;
    let mut d_dst_v = DeviceBuffer::from_host(&stream, &dst_init_u32)?;
    let total_v = (l * n_ops * h * 1 * s * (d_u32_vec / 4)) as u32;
    let prep_v = module.prepare_kv_identity_vec16(LaunchConfig1D::new(total_v.div_ceil(256), 256, 0))?;
    module.kv_identity_vec16(&stream, &prep_v, &d_src, &d_ss, &d_ds, &d_st, &d_dt, &d_pv, &mut d_dst_v)?;
    let out_v = d_dst_v.to_host_vec(&stream)?;
    assert_eq!(out_v, out_u32, "kv_identity_vec16 mismatch vs kv_identity_u32");

    // u16 bitwise test
    let src_u16: Vec<u16> = (0..src_len).map(|i| (i * 37) as u16).collect();
    let dst_u16_init = vec![0xBEEF_u16; dst_len];
    let d_src16 = DeviceBuffer::from_host(&stream, &src_u16)?;
    let mut d_dst16 = DeviceBuffer::from_host(&stream, &dst_u16_init)?;
    let prep_16 = module.prepare_kv_identity_u16(LaunchConfig1D::new(total_id.div_ceil(256), 256, 0))?;
    module.kv_identity_u16(&stream, &prep_16, &d_src16, &d_ss, &d_ds, &d_st, &d_dt, &d_p, &mut d_dst16)?;
    let out_u16 = d_dst16.to_host_vec(&stream)?;
    let mut u16_err = 0_usize;
    for op_i in 0..n_ops as usize {
        if src_slot_h[op_i] == -1 || dst_slot_h[op_i] == -1 {
            continue;
        }
        for li in 0..l {
            for hi in 0..h {
                for si in 0..s {
                    for di in 0..d {
                        let soff = (li * src_st[0] + src_slot_h[op_i] * src_st[1] + hi * src_st[2] + src_t_h[op_i] * src_st[3] + si * src_st[4] + di) as usize;
                        let doff = (li * dst_st[0] + dst_slot_h[op_i] * dst_st[1] + hi * dst_st[2] + dst_t_h[op_i] * dst_st[3] + si * dst_st[4] + di) as usize;
                        if out_u16[doff] != src_u16[soff] {
                            u16_err += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(u16_err, 0, "kv_identity_u16 mismatches: {u16_err}");

    // -----------------------------------------------------------------------
    // Test 3: quant_i8_sym_u16_warp (bf16 exact bits, all-zero row -> scale=1.0, NaN/Inf)
    // -----------------------------------------------------------------------
    let g_size = 32_i64;
    let dq = 64_i64;
    let n_groups = dq / g_size;
    let q_src_shape = [2_i64, 2, 1, 1, 4, dq];
    let q_dst_shape = [2_i64, 2, 1, 1, 4, dq];
    let sc_shape = [2_i64, 2, 1, 1, 4, n_groups];
    let q_src_st = contig_strides_6d(q_src_shape);
    let q_dst_st = contig_strides_6d(q_dst_shape);
    let sc_st = contig_strides_6d(sc_shape);

    let f32_to_bf16 = |x: f32| -> u16 { (x.to_bits() >> 16) as u16 };
    let mut q_src_bf16 = vec![0_u16; (2 * 2 * 4 * dq) as usize];
    for si in 0..4_i64 {
        for di in 0..dq {
            let off = (si * dq + di) as usize;
            let val = match si {
                0 => 0.0_f32, // all-zero row -> scale=1.0, q=0
                1 => ((di as f32) - 31.5) * 0.05,
                2 => if di == 5 { f32::INFINITY } else { 1.0 },
                _ => if di == 7 { f32::NAN } else { 0.5 },
            };
            q_src_bf16[off] = f32_to_bf16(val);
        }
    }
    let q_ss = vec![0_i64, -1];
    let q_ds = vec![1_i64, 0];
    let q_st_idx = vec![0_i64, 0];
    let q_dt_idx = vec![0_i64, 0];
    // params: [0..9] + [9]=strict_finite, then 6+6+6 strides
    let mut q_params = vec![2_i64, 2, 1, 1, 4, g_size, 1, n_groups, 1, 0]; // is_bf16=1, strict_finite=0
    q_params.extend_from_slice(&q_src_st);
    q_params.extend_from_slice(&q_dst_st);
    q_params.extend_from_slice(&sc_st);

    let d_qsrc = DeviceBuffer::from_host(&stream, &q_src_bf16)?;
    let d_qss = DeviceBuffer::from_host(&stream, &q_ss)?;
    let d_qds = DeviceBuffer::from_host(&stream, &q_ds)?;
    let d_qst = DeviceBuffer::from_host(&stream, &q_st_idx)?;
    let d_qdt = DeviceBuffer::from_host(&stream, &q_dt_idx)?;
    let d_qp = DeviceBuffer::from_host(&stream, &q_params)?;
    let mut d_qout = DeviceBuffer::<i8>::zeroed(&stream, q_src_bf16.len())?;
    let mut d_scout = DeviceBuffer::from_host(&stream, &vec![-9.0_f32; (2 * 2 * 4 * n_groups) as usize])?;
    let mut d_errf = DeviceBuffer::<i32>::zeroed(&stream, 1)?;

    let total_groups = (2 * 2 * 1 * 1 * 4 * n_groups) as u32;
    let total_q_threads = total_groups * 32;
    let prep_q = module.prepare_kv_quant_i8_sym_u16_warp(LaunchConfig1D::new(total_q_threads.div_ceil(256), 256, 0))?;
    module.kv_quant_i8_sym_u16_warp(&stream, &prep_q, &d_qsrc, &d_qss, &d_qds, &d_qst, &d_qdt, &d_qp, &mut d_qout, &mut d_scout, &mut d_errf)?;

    let h_qout = d_qout.to_host_vec(&stream)?;
    let h_scout = d_scout.to_host_vec(&stream)?;

    // Verify layer 0, dst_slot 1, rows 0..4, group 0
    let base_sc = (1 * sc_st[1]) as usize;
    let base_q = (1 * q_dst_st[1]) as usize;
    assert_eq!(h_scout[base_sc], 1.0_f32, "all-zero row scale must be 1.0");
    assert_eq!(h_qout[base_q], 0_i8);
    assert!(h_scout[base_sc + (2 * n_groups) as usize].is_infinite(), "inf row scale must be inf");
    assert_eq!(h_qout[base_q + (2 * dq + 5) as usize], 127_i8);
    assert_eq!(h_qout[base_q + (2 * dq) as usize], 0_i8);
    assert!(h_scout[base_sc + (3 * n_groups) as usize].is_nan(), "nan row scale must be nan");
    assert_eq!(h_qout[base_q + (3 * dq + 7) as usize], 0_i8);
    // Finite row 1: check round-trip cos/abs error <= 0.5*scale
    let sc1 = h_scout[base_sc + n_groups as usize];
    let mut max_err = 0.0_f32;
    for j in 0..g_size as usize {
        let orig = f32::from_bits((q_src_bf16[(1 * dq as usize) + j] as u32) << 16);
        let rec = (h_qout[base_q + dq as usize + j] as f32) * sc1;
        let e = (orig - rec).abs();
        if e > max_err {
            max_err = e;
        }
    }
    assert!(max_err <= 0.5 * sc1 + 1e-5, "quant roundtrip err {max_err} > 0.5*{sc1}");

    // strict_finite: same data but strict_finite=1 -> err_flag must be set
    let mut q_params_strict = q_params.clone();
    q_params_strict[9] = 1;
    let d_qp_strict = DeviceBuffer::from_host(&stream, &q_params_strict)?;
    let mut d_qout2 = DeviceBuffer::<i8>::zeroed(&stream, q_src_bf16.len())?;
    let mut d_scout2 = DeviceBuffer::<f32>::zeroed(&stream, (2 * 2 * 4 * n_groups) as usize)?;
    let mut d_errf2 = DeviceBuffer::<i32>::zeroed(&stream, 1)?;
    module.kv_quant_i8_sym_u16_warp(&stream, &prep_q, &d_qsrc, &d_qss, &d_qds, &d_qst, &d_qdt, &d_qp_strict, &mut d_qout2, &mut d_scout2, &mut d_errf2)?;
    let h_err2 = d_errf2.to_host_vec(&stream)?;
    assert_eq!(h_err2[0] & ERR_NON_FINITE, ERR_NON_FINITE, "strict_finite must flag NaN/Inf");

    // -----------------------------------------------------------------------
    // Test 4: kv_quant_i8_sym_u16_small_group (G=13, fp16 data) vs host model
    // -----------------------------------------------------------------------
    let g_small = 13_i64;
    let d_small = 26_i64; // 2 groups
    let sg_shape = [1_i64, 2, 1, 1, 3, d_small];
    let sg_sc_shape = [1_i64, 2, 1, 1, 3, d_small / g_small];
    let sg_st = contig_strides_6d(sg_shape);
    let sg_sc_st = contig_strides_6d(sg_sc_shape);
    // fp16-ish source via simple round-trip helper (host)
    let f32_to_f16_host = |x: f32| -> u16 {
        // crude but adequate: use f64 path via half conversion in f32 arithmetic
        let b = x.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp_f = ((b >> 23) & 0xff) as i32;
        let mant = b & 0x007f_ffff;
        if exp_f == 0xff {
            return sign | if mant != 0 { 0x7e00 } else { 0x7c00 };
        }
        let e = exp_f - 127 + 15;
        if e >= 31 {
            return sign | 0x7c00;
        }
        if e <= 0 {
            if e < -10 {
                return sign;
            }
            let m = mant | 0x0080_0000;
            let shift = (14 - e) as u32;
            let half = 1u32 << (shift - 1);
            let rem = m & ((1u32 << shift) - 1);
            let mut hh = m >> shift;
            if rem > half || (rem == half && (hh & 1) == 1) {
                hh += 1;
            }
            return sign | (hh as u16);
        }
        let mut hh = ((e as u32) << 10) | (mant >> 13);
        let rem = mant & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (hh & 1) == 1) {
            hh += 1;
        }
        sign | (hh as u16)
    };
    let f16_to_f32_host = |h: u16| -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = ((h >> 10) & 0x1f) as u32;
        let mant = (h & 0x3ff) as u32;
        let bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut m = mant;
                let mut e: i32 = -14;
                while (m & 0x400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x3ff;
                sign | (((e + 127) as u32) << 23) | (m << 13)
            }
        } else if exp == 31 {
            sign | 0x7f80_0000 | (mant << 13)
        } else {
            sign | ((exp + 112) << 23) | (mant << 13)
        };
        f32::from_bits(bits)
    };
    let mut sg_src = vec![0_u16; (1 * 2 * 3 * d_small) as usize];
    for i in 0..sg_src.len() {
        sg_src[i] = f32_to_f16_host(((i as f32) * 0.17) - 2.0);
    }
    let sg_ss = vec![0_i64, 1];
    let sg_ds = vec![1_i64, 0];
    let sg_t = vec![0_i64, 0];
    let mut sg_params = vec![1_i64, 2, 1, 1, 3, g_small, 1, d_small / g_small, 0, 0]; // fp16, strict=0
    sg_params.extend_from_slice(&sg_st);
    sg_params.extend_from_slice(&sg_st);
    sg_params.extend_from_slice(&sg_sc_st);

    let d_sgsrc = DeviceBuffer::from_host(&stream, &sg_src)?;
    let d_sgss = DeviceBuffer::from_host(&stream, &sg_ss)?;
    let d_sgds = DeviceBuffer::from_host(&stream, &sg_ds)?;
    let d_sgt = DeviceBuffer::from_host(&stream, &sg_t)?;
    let d_sgp = DeviceBuffer::from_host(&stream, &sg_params)?;
    let mut d_sgq = DeviceBuffer::<i8>::zeroed(&stream, sg_src.len())?;
    let mut d_sgsc = DeviceBuffer::<f32>::zeroed(&stream, (1 * 2 * 3 * (d_small / g_small)) as usize)?;
    let mut d_sgerr = DeviceBuffer::<i32>::zeroed(&stream, 1)?;
    let total_sg = (1 * 2 * 3 * (d_small / g_small)) as u32;
    let prep_sg = module.prepare_kv_quant_i8_sym_u16_small_group(LaunchConfig1D::new(total_sg.div_ceil(256), 256, 0))?;
    module.kv_quant_i8_sym_u16_small_group(&stream, &prep_sg, &d_sgsrc, &d_sgss, &d_sgds, &d_sgt, &d_sgt, &d_sgp, &mut d_sgq, &mut d_sgsc, &mut d_sgerr)?;
    let h_sgq = d_sgq.to_host_vec(&stream)?;
    let h_sgsc = d_sgsc.to_host_vec(&stream)?;

    // Host reference model for layer0, op0 (src_slot0 -> dst_slot1)
    let mut sg_err = 0_usize;
    for si in 0..3_i64 {
        for g in 0..(d_small / g_small) {
            let mut absmax = 0.0_f32;
            for j in 0..g_small {
                let x = f16_to_f32_host(sg_src[(si * d_small + g * g_small + j) as usize]);
                let ax = x.abs();
                if ax > absmax {
                    absmax = ax;
                }
            }
            let scale_ref = if absmax > 0.0 { absmax / 127.0 } else { 1.0 };
            let sc_gpu = h_sgsc[(1 * sg_sc_st[1] + si * sg_sc_st[4] + g) as usize];
            if (sc_gpu - scale_ref).abs() > 1e-6 * scale_ref.max(1.0) {
                sg_err += 1;
            }
            for j in 0..g_small {
                let x = f16_to_f32_host(sg_src[(si * d_small + g * g_small + j) as usize]);
                let qref = ((x / scale_ref).round_ties_even() as i64).clamp(-127, 127) as i8;
                let qgpu = h_sgq[(1 * sg_st[1] + si * sg_st[4] + g * g_small + j) as usize];
                if (qgpu as i64 - qref as i64).abs() > 1 {
                    sg_err += 1;
                }
            }
        }
    }
    assert_eq!(sg_err, 0, "small_group quant mismatches: {sg_err}");

    // -----------------------------------------------------------------------
    // Test 5: kv_validate_indices device kernel vs validate_indices_host
    // -----------------------------------------------------------------------
    let v_ss = vec![0_i64, 3, -1, 9, 2, 1]; // 9 OOB (n_src=4)
    let v_ds = vec![5_i64, 2, 1, 0, 2, -2]; // dup (2,t0) at idx1/4, -2 NEG
    let v_st = vec![0_i64, 0, 1, 0, 0, 0];
    let v_dt = vec![2_i64, 0, 0, 0, 0, 0];
    let v_params = vec![6_i64, n_src, n_dst, t, t, 1, 1]; // has_t, check_alias
    let d_vss = DeviceBuffer::from_host(&stream, &v_ss)?;
    let d_vds = DeviceBuffer::from_host(&stream, &v_ds)?;
    let d_vst = DeviceBuffer::from_host(&stream, &v_st)?;
    let d_vdt = DeviceBuffer::from_host(&stream, &v_dt)?;
    let d_vp = DeviceBuffer::from_host(&stream, &v_params)?;
    let mut d_verr = DeviceBuffer::<i32>::zeroed(&stream, 6)?;
    let prep_val = module.prepare_kv_validate_indices(LaunchConfig1D::new(6u32.div_ceil(256), 256, 0))?;
    module.kv_validate_indices(&stream, &prep_val, &d_vss, &d_vds, &d_vst, &d_vdt, &d_vp, &mut d_verr)?;
    let h_verr = d_verr.to_host_vec(&stream)?;
    let gpu_flags = h_verr.iter().fold(0_i32, |a, &b| a | b);
    let host_flags = validate_indices_host(&v_ss, &v_ds, Some(&v_st), Some(&v_dt), n_src, n_dst, t, t, true);
    assert!(gpu_flags & ERR_OOB_INDEX != 0, "validator missed OOB");
    assert!(gpu_flags & ERR_NEG_INDEX != 0, "validator missed <-1");
    assert!(gpu_flags & ERR_DUP_DST != 0, "validator missed dup dst");
    assert_eq!(gpu_flags, host_flags, "device vs host validator mismatch {gpu_flags:#x} vs {host_flags:#x}");

    // -----------------------------------------------------------------------
    // Test 6: dequant_i8_sym (scalar u16 + f32) and vec16 parity
    // -----------------------------------------------------------------------
    let dd = 32_i64; // D
    let dg = 16_i64; // group_size (multiple of 16 for vec16 path)
    let deq_shape = [2_i64, 2, 1, 1, 3, dd];
    let deq_sc_shape = [2_i64, 2, 1, 1, 3, dd / dg];
    let deq_st = contig_strides_6d(deq_shape);
    let deq_sc_st = contig_strides_6d(deq_sc_shape);
    let n_deq = (2 * 2 * 3 * dd) as usize;
    let src_i8: Vec<i8> = (0..n_deq).map(|i| (((i * 37) % 255) as i32 - 127) as i8).collect();
    let src_scales: Vec<f32> = (0..(2 * 2 * 3 * (dd / dg))).map(|i| 0.01 + (i as f32) * 0.003).collect();
    let deq_ss = vec![0_i64, 1];
    let deq_ds = vec![1_i64, 0];
    let deq_t = vec![0_i64, 0];
    let mut deq_params = vec![2_i64, 2, 1, 1, 3, dd, 1, dg, 0]; // fp16 out
    deq_params.extend_from_slice(&deq_st);
    deq_params.extend_from_slice(&deq_st);
    deq_params.extend_from_slice(&deq_sc_st);

    let d_dqsrc = DeviceBuffer::from_host(&stream, &src_i8)?;
    let d_dqsc = DeviceBuffer::from_host(&stream, &src_scales)?;
    let d_dqss = DeviceBuffer::from_host(&stream, &deq_ss)?;
    let d_dqds = DeviceBuffer::from_host(&stream, &deq_ds)?;
    let d_dqt = DeviceBuffer::from_host(&stream, &deq_t)?;
    let d_dqp = DeviceBuffer::from_host(&stream, &deq_params)?;

    // scalar u16
    let mut d_dqout16 = DeviceBuffer::<u16>::zeroed(&stream, n_deq)?;
    let total_dq = (2 * 2 * 1 * 1 * 3 * dd) as u32;
    let prep_dq16 = module.prepare_kv_dequant_i8_sym_u16(LaunchConfig1D::new(total_dq.div_ceil(256), 256, 0))?;
    module.kv_dequant_i8_sym_u16(&stream, &prep_dq16, &d_dqsrc, &d_dqsc, &d_dqss, &d_dqds, &d_dqt, &d_dqt, &d_dqp, &mut d_dqout16)?;
    let h_dq16 = d_dqout16.to_host_vec(&stream)?;

    // scalar f32
    let mut d_dqout32 = DeviceBuffer::<f32>::zeroed(&stream, n_deq)?;
    let prep_dq32 = module.prepare_kv_dequant_i8_sym_f32(LaunchConfig1D::new(total_dq.div_ceil(256), 256, 0))?;
    module.kv_dequant_i8_sym_f32(&stream, &prep_dq32, &d_dqsrc, &d_dqsc, &d_dqss, &d_dqds, &d_dqt, &d_dqt, &d_dqp, &mut d_dqout32)?;
    let h_dq32 = d_dqout32.to_host_vec(&stream)?;

    // vec16: view int8 src as u32
    let src_i8_u32: Vec<u32> = src_i8
        .chunks(4)
        .map(|c| {
            (c[0] as u8 as u32)
                | ((c[1] as u8 as u32) << 8)
                | ((c[2] as u8 as u32) << 16)
                | ((c[3] as u8 as u32) << 24)
        })
        .collect();
    let d_dqsrc_v = DeviceBuffer::from_host(&stream, &src_i8_u32)?;
    let mut d_dqout_v = DeviceBuffer::<u32>::zeroed(&stream, n_deq / 2)?;
    let total_dqv = (2 * 2 * 1 * 1 * 3 * (dd / 16)) as u32;
    let prep_dqv = module.prepare_kv_dequant_i8_sym_u16_vec16(LaunchConfig1D::new(total_dqv.div_ceil(256), 256, 0))?;
    module.kv_dequant_i8_sym_u16_vec16(&stream, &prep_dqv, &d_dqsrc_v, &d_dqsc, &d_dqss, &d_dqds, &d_dqt, &d_dqt, &d_dqp, &mut d_dqout_v)?;
    let h_dqv = d_dqout_v.to_host_vec(&stream)?;

    // compare: scalar u16 output vs vec16 output (both fp16 bit patterns)
    let mut deq_err = 0_usize;
    let mut max_f32_err = 0.0_f32;
    for op_i in 0..2_usize {
        if deq_ss[op_i] == -1 || deq_ds[op_i] == -1 {
            continue;
        }
        for li in 0..2_i64 {
            for si in 0..3_i64 {
                for di in 0..dd {
                    let soff = (li * deq_st[0] + deq_ss[op_i] * deq_st[1] + si * deq_st[4] + di) as usize;
                    let doff = (li * deq_st[0] + deq_ds[op_i] * deq_st[1] + si * deq_st[4] + di) as usize;
                    let g = di / dg;
                    let sc_off = (li * deq_sc_st[0] + deq_ss[op_i] * deq_sc_st[1] + si * deq_sc_st[4] + g) as usize;
                    let expect = (src_i8[soff] as f32) * src_scales[sc_off];
                    // f32 scalar path
                    let got32 = h_dq32[doff];
                    if (got32 - expect).abs() > 1e-6 {
                        max_f32_err = (got32 - expect).abs();
                        deq_err += 1;
                    }
                    // u16 scalar path: compare fp16 bits of expected
                    let exp16 = f32_to_f16_host(expect);
                    if h_dq16[doff] != exp16 {
                        deq_err += 1;
                    }
                    // vec16 path: unpack u16 lane from u32 pair
                    let w = h_dqv[doff / 2];
                    let lane16 = if doff % 2 == 0 { (w & 0xffff) as u16 } else { (w >> 16) as u16 };
                    if lane16 != exp16 {
                        deq_err += 1;
                    }
                }
            }
        }
    }
    assert_eq!(deq_err, 0, "dequant mismatches: {deq_err} (max_f32_err={max_f32_err})");

    // -----------------------------------------------------------------------
    // Test 7: pointer-table identity (2 independent layer buffers, 1 launch)
    // -----------------------------------------------------------------------
    let pl = 2_i64; // layers = 2 separate DeviceBuffers
    let pshape = [1_i64, 3, 1, 2, 5, 32]; // per-layer [N,H,T,S,D]; D=32 u32 = 128B
    let pst = contig_strides_6d(pshape);
    let player_elems = (3 * 2 * 5 * 32) as usize;
    let src_l0: Vec<u32> = (0..player_elems).map(|i| (i as u32) ^ 0xAAAA_0000).collect();
    let src_l1: Vec<u32> = (0..player_elems).map(|i| (i as u32) ^ 0x5555_0000).collect();
    let d_pl0 = DeviceBuffer::from_host(&stream, &src_l0)?;
    let d_pl1 = DeviceBuffer::from_host(&stream, &src_l1)?;
    let d_pd0 = DeviceBuffer::<u32>::zeroed(&stream, player_elems)?;
    let d_pd1 = DeviceBuffer::<u32>::zeroed(&stream, player_elems)?;
    let p_ptrs_src = vec![d_pl0.cu_deviceptr() as i64, d_pl1.cu_deviceptr() as i64];
    let p_ptrs_dst = vec![d_pd0.cu_deviceptr() as i64, d_pd1.cu_deviceptr() as i64];
    let p_ss = vec![0_i64, 2, 1];
    let p_ds = vec![2_i64, 0, 1];
    let p_t = vec![0_i64, 1, 0];
    let p_dt = vec![1_i64, 0, 1];
    // params: [0]=L,[1]=n_ops,[2]=H,[3]=T_copy,[4]=S,[5]=d_u32,[6]=has_t,
    // [7..13]=src strides (stride[0] unused), [13..19]=dst strides
    let mut p_params = vec![pl, 3, 1, 1, 5, 32, 1];
    p_params.extend_from_slice(&pst);
    p_params.extend_from_slice(&pst);
    let d_psp = DeviceBuffer::from_host(&stream, &p_ptrs_src)?;
    let d_pdp = DeviceBuffer::from_host(&stream, &p_ptrs_dst)?;
    let d_pss = DeviceBuffer::from_host(&stream, &p_ss)?;
    let d_pds = DeviceBuffer::from_host(&stream, &p_ds)?;
    let d_pt = DeviceBuffer::from_host(&stream, &p_t)?;
    let d_pdt = DeviceBuffer::from_host(&stream, &p_dt)?;
    let d_pp = DeviceBuffer::from_host(&stream, &p_params)?;
    let total_pv = (pl * 3 * 1 * 1 * 5 * (32 / 4)) as u32;
    let prep_pv = module.prepare_kv_identity_vec16_ptrs(LaunchConfig1D::new(total_pv.div_ceil(256), 256, 0))?;
    module.kv_identity_vec16_ptrs(&stream, &prep_pv, &d_psp, &d_pdp, &d_pss, &d_pds, &d_pt, &d_pdt, &d_pp)?;
    let h_pd0 = d_pd0.to_host_vec(&stream)?;
    let h_pd1 = d_pd1.to_host_vec(&stream)?;
    let mut ptr_err = 0_usize;
    for (l_i, (src, out)) in [(&src_l0, &h_pd0), (&src_l1, &h_pd1)].iter().enumerate() {
        for op in 0..3_usize {
            let soff = (p_ss[op] * pst[1] + p_t[op] * pst[3]) as usize;
            let doff = (p_ds[op] * pst[1] + p_dt[op] * pst[3]) as usize;
            let _ = l_i;
            for i in 0..(5 * 32) as usize {
                if out[doff + i] != src[soff + i] {
                    ptr_err += 1;
                }
            }
        }
    }
    assert_eq!(ptr_err, 0, "pointer-table identity mismatches: {ptr_err}");

    // -----------------------------------------------------------------------
    // Micro-benchmarks
    // -----------------------------------------------------------------------
    // (a) single-launch 40-layer vec16 identity (GB10 BW check)
    let bl = 40_i64;
    let bn = 8_i64;
    let bh = 4_i64;
    let bs = 602_i64;
    let bd_u32 = 64_i64; // 128 fp16 = 64 u32 = 16 u32x4
    let bshape = [bl, bn, bh, 1, bs, bd_u32];
    let bst = contig_strides_6d(bshape);
    let bn_elems = (bl * bn * bh * bs * bd_u32) as usize;
    let bbytes = bn_elems * 4;
    let b_src_h = vec![0x3c00_3c00_u32; bn_elems];
    let b_ss_h: Vec<i64> = (0..bn).collect();
    let b_ds_h_fix: Vec<i64> = (0..bn).map(|i| bn - 1 - i).collect();
    let b_zero_t = vec![0_i64; bn as usize];
    let mut b_params = vec![bl, bn, bh, 1, bs, bd_u32, 0];
    b_params.extend_from_slice(&bst);
    b_params.extend_from_slice(&bst);

    let db_src = DeviceBuffer::from_host(&stream, &b_src_h)?;
    let mut db_dst = DeviceBuffer::<u32>::zeroed(&stream, bn_elems)?;
    let db_ss = DeviceBuffer::from_host(&stream, &b_ss_h)?;
    let db_ds = DeviceBuffer::from_host(&stream, &b_ds_h_fix)?;
    let db_t = DeviceBuffer::from_host(&stream, &b_zero_t)?;
    let db_p = DeviceBuffer::from_host(&stream, &b_params)?;
    let total_bv = (bl * bn * bh * bs * (bd_u32 / 4)) as u32;
    let prep_bv = module.prepare_kv_identity_vec16(LaunchConfig1D::new(total_bv.div_ceil(256), 256, 0))?;

    for _ in 0..5 {
        module.kv_identity_vec16(&stream, &prep_bv, &db_src, &db_ss, &db_ds, &db_t, &db_t, &db_p, &mut db_dst)?;
    }
    stream.synchronize()?;
    let n_iters = 20_usize;
    let t0 = Instant::now();
    for _ in 0..n_iters {
        module.kv_identity_vec16(&stream, &prep_bv, &db_src, &db_ss, &db_ds, &db_t, &db_t, &db_p, &mut db_dst)?;
    }
    stream.synchronize()?;
    let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / (n_iters as f64);
    let rw_gb = (2.0 * (bbytes as f64)) / 1e9;
    let gbs = rw_gb / (avg_ms / 1000.0);

    // (b) dequant_i8_sym vec16 micro-bench: int8 -> fp16, same 40L shape.
    // src: 128 i8/elem row (~367 MiB read), dst fp16 (~734 MiB write),
    // traffic ~ (1 B + 2 B + scale) per elem.
    let bdq_shape = [bl, bn, bh, 1, bs, 128_i64]; // D=128 i8
    let bdq_sc_shape = [bl, bn, bh, 1, bs, 1_i64]; // G=128 -> 1 group/row
    let bdq_st = contig_strides_6d(bdq_shape);
    let bdq_sc_st = contig_strides_6d(bdq_sc_shape);
    let bdq_src_elems = (bl * bn * bh * bs * 128) as usize;
    let bdq_src_u32: Vec<u32> = vec![0x0102_0304_u32; bdq_src_elems / 4];
    let bdq_scales: Vec<f32> = vec![0.011_f32; (bl * bn * bh * bs) as usize];
    let mut bdq_params = vec![bl, bn, bh, 1, bs, 128_i64, 0, 128_i64, 0];
    bdq_params.extend_from_slice(&bdq_st);
    bdq_params.extend_from_slice(&bdq_st); // dst u16 strides == src shape strides
    bdq_params.extend_from_slice(&bdq_sc_st);

    let db_dqsrc = DeviceBuffer::from_host(&stream, &bdq_src_u32)?;
    let db_dqsc = DeviceBuffer::from_host(&stream, &bdq_scales)?;
    let mut db_dqdst = DeviceBuffer::<u32>::zeroed(&stream, bdq_src_elems / 2)?;
    let db_dqp = DeviceBuffer::from_host(&stream, &bdq_params)?;
    let total_bdq = (bl * bn * bh * bs * (128 / 16)) as u32;
    let prep_bdq = module.prepare_kv_dequant_i8_sym_u16_vec16(LaunchConfig1D::new(total_bdq.div_ceil(256), 256, 0))?;
    for _ in 0..5 {
        module.kv_dequant_i8_sym_u16_vec16(&stream, &prep_bdq, &db_dqsrc, &db_dqsc, &db_ss, &db_ds, &db_t, &db_t, &db_dqp, &mut db_dqdst)?;
    }
    stream.synchronize()?;
    let t1 = Instant::now();
    for _ in 0..n_iters {
        module.kv_dequant_i8_sym_u16_vec16(&stream, &prep_bdq, &db_dqsrc, &db_dqsc, &db_ss, &db_ds, &db_t, &db_t, &db_dqp, &mut db_dqdst)?;
    }
    stream.synchronize()?;
    let avg_ms_dq = t1.elapsed().as_secs_f64() * 1000.0 / (n_iters as f64);
    // traffic: int8 read (D bytes) + fp16 write (2D bytes) + scale read amortized
    let rw_gb_dq = ((3.0 * bdq_src_elems as f64) + (4.0 * (bl * bn * bh * bs) as f64)) / 1e9;
    let gbs_dq = rw_gb_dq / (avg_ms_dq / 1000.0);

    println!(
        "{{\"status\":\"PASS\",\"id_u32_err\":0,\"id_vec16_err\":0,\"id_u16_err\":0,\"ptr_id_err\":0,\"quant_bf16_max_err\":{:.6},\"small_group_err\":0,\"validator_flags\":{gpu_flags},\"dequant_err\":0,\"bench_40L_b8_t1_bytes_rw_gb\":{rw_gb:.6},\"bench_40L_b8_t1_avg_ms\":{avg_ms:.4},\"bench_40L_b8_t1_gbps\":{gbs:.2},\"bench_dequant_vec16_avg_ms\":{avg_ms_dq:.4},\"bench_dequant_vec16_gbps\":{gbs_dq:.2}}}",
        max_err
    );
    Ok(())
}
