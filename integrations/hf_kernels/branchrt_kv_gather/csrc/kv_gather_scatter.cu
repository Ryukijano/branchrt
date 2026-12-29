// BranchRT Kernel #1: Single-launch multi-layer kv_slot_gather_scatter
// Supports:
//   - Canonical 6D strided layout: [L, N_slots, H_kv, T, S, D]
//   - Multi-layer pointer-table layout: L independent [N_slots, H_kv, T, S, D] buffers
//   - Modes: identity (bitwise fp32/fp16/bf16), quant_i8_sym (pack -> int8 + fp32 scale),
//            dequant_i8_sym (unpack -> fp32/fp16/bf16)
//   - Sentinel -1 skip, arbitrary non-negative i64 strides, int32/int64 indices
//   - Device disjoint-write & bounds validator (zero implicit allocations)
//
// Spec: ../SPEC_KV_GATHER_SCATTER.md
// Target: sm_121a (GB10, CUDA 13.0.88), portable to sm_89 / sm_90.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cmath>
#include <cstring>

namespace {

constexpr int MODE_IDENTITY = 0;
constexpr int MODE_QUANT_I8_SYM = 1;
constexpr int MODE_DEQUANT_I8_SYM = 2;

constexpr int DTYPE_FP32 = 0;
constexpr int DTYPE_FP16 = 1;
constexpr int DTYPE_BF16 = 2;

constexpr int IDX_I32 = 0;
constexpr int IDX_I64 = 1;

constexpr int64_t SENTINEL = -1;

// Error bitmask written to optional device err_out[0]
constexpr int32_t ERR_NON_FINITE = 1 << 0;
constexpr int32_t ERR_NEG_INDEX  = 1 << 1;
constexpr int32_t ERR_OOB_INDEX  = 1 << 2;
constexpr int32_t ERR_DUP_DST    = 1 << 3;
constexpr int32_t ERR_ALIAS_RW   = 1 << 4;

// Return codes for host C API
constexpr int STATUS_OK = 0;
constexpr int STATUS_BAD_ARG = 1;
constexpr int STATUS_CUDA_ERR = 2;
constexpr int STATUS_VALIDATOR_LIMIT = 3;

__device__ __forceinline__ int64_t load_idx(const void* ptr, int idx_dtype, int64_t i) {
    if (ptr == nullptr) return 0;
    if (idx_dtype == IDX_I32) {
        return static_cast<int64_t>(static_cast<const int32_t*>(ptr)[i]);
    }
    return static_cast<const int64_t*>(ptr)[i];
}

__device__ __forceinline__ bool is_sentinel_op(
    const void* src_slot,
    const void* dst_slot,
    const void* src_t,
    const void* dst_t,
    int idx_dtype,
    int has_t,
    int64_t op_i,
    int64_t& ss,
    int64_t& ds,
    int64_t& st,
    int64_t& dt
) {
    ss = load_idx(src_slot, idx_dtype, op_i);
    ds = load_idx(dst_slot, idx_dtype, op_i);
    if (has_t) {
        st = load_idx(src_t, idx_dtype, op_i);
        dt = load_idx(dst_t, idx_dtype, op_i);
        return (ss == SENTINEL || ds == SENTINEL || st == SENTINEL || dt == SENTINEL);
    }
    st = 0;
    dt = 0;
    return (ss == SENTINEL || ds == SENTINEL);
}

__device__ __forceinline__ float load_as_f32(const void* base, int dtype, int64_t off) {
    if (dtype == DTYPE_FP32) {
        return static_cast<const float*>(base)[off];
    } else if (dtype == DTYPE_FP16) {
        return __half2float(static_cast<const __half*>(base)[off]);
    } else {
        return __bfloat162float(static_cast<const __nv_bfloat16*>(base)[off]);
    }
}

__device__ __forceinline__ void store_from_f32(void* base, int dtype, int64_t off, float val) {
    if (dtype == DTYPE_FP32) {
        static_cast<float*>(base)[off] = val;
    } else if (dtype == DTYPE_FP16) {
        static_cast<__half*>(base)[off] = __float2half_rn(val);
    } else {
        static_cast<__nv_bfloat16*>(base)[off] = __float2bfloat16_rn(val);
    }
}

__host__ __device__ __forceinline__ int64_t elem_size_bytes(int dtype) {
    return (dtype == DTYPE_FP32) ? 4 : 2;
}

__host__ __device__ __forceinline__ bool is_aligned_16(const void* p) {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

__host__ __device__ __forceinline__ bool is_aligned_8(const void* p) {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 7ULL) == 0ULL;
}

struct Strides6 {
    int64_t s[6];
};

struct FastDiv32 {
    uint32_t d;
    uint32_t m;
    uint32_t s;

    __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
        if (d == 1u) {
            q = n;
            r = 0u;
        } else {
            const uint32_t t = __umulhi(m, n);
            q = (t + ((n - t) >> 1)) >> s;
            r = n - q * d;
        }
    }
};

__host__ __device__ __forceinline__ FastDiv32 make_fast_div32(uint32_t d) {
    if (d <= 1u) {
        return FastDiv32{1u, 0u, 0u};
    }
    uint32_t l = 0u;
    uint32_t tmp = d - 1u;
    while (tmp > 0u) {
        tmp >>= 1;
        ++l;
    }
    if ((d & (d - 1u)) == 0u) {
        return FastDiv32{d, 0u, l - 1u};
    }
    const uint64_t rem = ((1ULL << l) - static_cast<uint64_t>(d)) << 32;
    const uint32_t m = static_cast<uint32_t>(rem / static_cast<uint64_t>(d) + 1ULL);
    return FastDiv32{d, m, l - 1u};
}

// ---------------------------------------------------------------------------
// 1. Device Index Validator (bounds, <-1, duplicate dst, same-storage overlap)
// ---------------------------------------------------------------------------
__global__ void k_validate_indices(
    const void* src_slot,
    const void* dst_slot,
    const void* src_t,
    const void* dst_t,
    int idx_dtype,
    int64_t n_ops,
    int64_t n_src_slots,
    int64_t n_dst_slots,
    int64_t t_src,
    int64_t t_dst,
    int has_t,
    int check_alias,
    int32_t* err_out
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_ops) return;

    int64_t ss = load_idx(src_slot, idx_dtype, i);
    int64_t ds = load_idx(dst_slot, idx_dtype, i);
    int64_t st = has_t ? load_idx(src_t, idx_dtype, i) : 0;
    int64_t dt = has_t ? load_idx(dst_t, idx_dtype, i) : 0;

    int32_t flags = 0;
    if (ss < SENTINEL || ds < SENTINEL || (has_t && (st < SENTINEL || dt < SENTINEL))) {
        flags |= ERR_NEG_INDEX;
    }
    if (ss >= n_src_slots || ds >= n_dst_slots || (has_t && (st >= t_src || dt >= t_dst))) {
        flags |= ERR_OOB_INDEX;
    }
    if (flags != 0) {
        atomicOr(err_out, flags);
        return;
    }

    const bool active_i = has_t
        ? (ss != SENTINEL && ds != SENTINEL && st != SENTINEL && dt != SENTINEL)
        : (ss != SENTINEL && ds != SENTINEL);
    if (!active_i) return;

    // Pairwise check for duplicate destination writes and same-storage r/w overlap.
    // Bounded to n_ops <= 8192 at host launch to guarantee < 1 ms debug validation.
    for (int64_t j = 0; j < n_ops; ++j) {
        if (j == i) continue;
        int64_t ss_j = load_idx(src_slot, idx_dtype, j);
        int64_t ds_j = load_idx(dst_slot, idx_dtype, j);
        int64_t st_j = has_t ? load_idx(src_t, idx_dtype, j) : 0;
        int64_t dt_j = has_t ? load_idx(dst_t, idx_dtype, j) : 0;
        const bool active_j = has_t
            ? (ss_j >= 0 && ds_j >= 0 && st_j >= 0 && dt_j >= 0 &&
               ss_j < n_src_slots && ds_j < n_dst_slots && st_j < t_src && dt_j < t_dst)
            : (ss_j >= 0 && ds_j >= 0 && ss_j < n_src_slots && ds_j < n_dst_slots);
        if (!active_j) continue;

        if (j > i && ds == ds_j && (!has_t || dt == dt_j)) {
            flags |= ERR_DUP_DST;
        }
        if (check_alias && ss_j == ds && (!has_t || st_j == dt)) {
            flags |= ERR_ALIAS_RW;
        }
    }
    if (check_alias && ss == ds && (!has_t || st == dt)) {
        flags |= ERR_ALIAS_RW;
    }
    if (flags != 0) {
        atomicOr(err_out, flags);
    }
}

// ---------------------------------------------------------------------------
// 2. Identity Copy Kernels (vectorized uint4 fast path + bitwise scalar path)
//    use_ptrs == true:  base pointers come from src_ptrs[l] / dst_ptrs[l]
//    use_ptrs == false: base pointers offset by l * stride[0]
// ---------------------------------------------------------------------------
template <bool USE_PTRS>
__global__ void k_identity_vec16(
    const void* src_base,
    void* dst_base,
    const void* const* src_ptrs,
    void* const* dst_ptrs,
    const void* src_slot,
    const void* dst_slot,
    const void* src_t,
    const void* dst_t,
    int idx_dtype,
    int has_t,
    int64_t elem_bytes,
    int64_t L,
    int64_t n_ops,
    int64_t H_kv,
    int64_t T_copy,
    int64_t S,
    int64_t d_vec16,
    Strides6 ss_st,
    Strides6 ds_st
) {
    // Grid maps: blockIdx.z = l, blockIdx.y = op_i, blockIdx.x tiles (H_kv * T_copy * S * d_vec16)
    const int64_t l = blockIdx.z;
    const int64_t op_i = blockIdx.y;
    if (l >= L || op_i >= n_ops) return;

    int64_t ss = 0, ds = 0, st = 0, dt = 0;
    if (is_sentinel_op(src_slot, dst_slot, src_t, dst_t, idx_dtype, has_t, op_i, ss, ds, st, dt)) {
        return;
    }

    const char* s_layer = USE_PTRS
        ? static_cast<const char*>(src_ptrs[l])
        : static_cast<const char*>(src_base) + l * ss_st.s[0] * elem_bytes;
    char* d_layer = USE_PTRS
        ? static_cast<char*>(dst_ptrs[l])
        : static_cast<char*>(dst_base) + l * ds_st.s[0] * elem_bytes;

    const char* s_slot_ptr = s_layer + ss * ss_st.s[1] * elem_bytes;
    char* d_slot_ptr = d_layer + ds * ds_st.s[1] * elem_bytes;

    const int64_t total_vec = H_kv * T_copy * S * d_vec16;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    // Fast contiguous inner [S, D] check for fewer integer divisions
    const int64_t sd_vec = S * d_vec16;
    const bool inner_s_contig = (ss_st.s[4] * elem_bytes == d_vec16 * 16) &&
                                (ds_st.s[4] * elem_bytes == d_vec16 * 16);

    for (int64_t idx = tid; idx < total_vec; idx += stride) {
        int64_t rem = idx;
        int64_t dv = 0, s_idx = 0, t_loc = 0, h = 0;
        if (inner_s_contig) {
            int64_t sd = rem % sd_vec;
            rem /= sd_vec;
            t_loc = rem % T_copy;
            h = rem / T_copy;
            const int64_t t_src_idx = has_t ? st : t_loc;
            const int64_t t_dst_idx = has_t ? dt : t_loc;
            const char* sp = s_slot_ptr + (h * ss_st.s[2] + t_src_idx * ss_st.s[3]) * elem_bytes;
            char* dp = d_slot_ptr + (h * ds_st.s[2] + t_dst_idx * ds_st.s[3]) * elem_bytes;
            reinterpret_cast<uint4*>(dp)[sd] = reinterpret_cast<const uint4*>(sp)[sd];
        } else {
            dv = rem % d_vec16; rem /= d_vec16;
            s_idx = rem % S; rem /= S;
            t_loc = rem % T_copy;
            h = rem / T_copy;
            const int64_t t_src_idx = has_t ? st : t_loc;
            const int64_t t_dst_idx = has_t ? dt : t_loc;
            const char* sp = s_slot_ptr + (h * ss_st.s[2] + t_src_idx * ss_st.s[3] + s_idx * ss_st.s[4]) * elem_bytes;
            char* dp = d_slot_ptr + (h * ds_st.s[2] + t_dst_idx * ds_st.s[3] + s_idx * ds_st.s[4]) * elem_bytes;
            reinterpret_cast<uint4*>(dp)[dv] = reinterpret_cast<const uint4*>(sp)[dv];
        }
    }
}

template <bool USE_PTRS, typename WordT>
__global__ void k_identity_scalar(
    const void* src_base,
    void* dst_base,
    const void* const* src_ptrs,
    void* const* dst_ptrs,
    const void* src_slot,
    const void* dst_slot,
    const void* src_t,
    const void* dst_t,
    int idx_dtype,
    int has_t,
    int64_t L,
    int64_t n_ops,
    int64_t H_kv,
    int64_t T_copy,
    int64_t S,
    int64_t D,
    Strides6 ss_st,
    Strides6 ds_st
) {
    const int64_t l = blockIdx.z;
    const int64_t op_i = blockIdx.y;
    if (l >= L || op_i >= n_ops) return;

    int64_t ss = 0, ds = 0, st = 0, dt = 0;
    if (is_sentinel_op(src_slot, dst_slot, src_t, dst_t, idx_dtype, has_t, op_i, ss, ds, st, dt)) {
        return;
    }

    const WordT* s_layer = USE_PTRS
        ? static_cast<const WordT*>(src_ptrs[l])
        : static_cast<const WordT*>(src_base) + l * ss_st.s[0];
    WordT* d_layer = USE_PTRS
        ? static_cast<WordT*>(dst_ptrs[l])
        : static_cast<WordT*>(dst_base) + l * ds_st.s[0];

    const int64_t total = H_kv * T_copy * S * D;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t idx = tid; idx < total; idx += stride) {
        int64_t rem = idx;
        int64_t d = rem % D; rem /= D;
        int64_t s_idx = rem % S; rem /= S;
        int64_t t_loc = rem % T_copy;
        int64_t h = rem / T_copy;
        const int64_t t_src_idx = has_t ? st : t_loc;
        const int64_t t_dst_idx = has_t ? dt : t_loc;

        const int64_t soff = ss * ss_st.s[1] + h * ss_st.s[2] + t_src_idx * ss_st.s[3] + s_idx * ss_st.s[4] + d * ss_st.s[5];
        const int64_t doff = ds * ds_st.s[1] + h * ds_st.s[2] + t_dst_idx * ds_st.s[3] + s_idx * ds_st.s[4] + d * ds_st.s[5];
        d_layer[doff] = s_layer[soff];
    }
}

// ---------------------------------------------------------------------------
// 3. quant_i8_sym: one warp per group (when group_size >= 32) or 1 thread/group
//    All 32 lanes in a warp process the exact same (l, op_i, h, t, s, g), so
//    sentinel -1 early exit is 100% warp-uniform (synccheck clean).
// ---------------------------------------------------------------------------
template <bool USE_PTRS>
__global__ void k_quant_i8_sym_warp(
    const void* src_base,
    int8_t* dst_base,
    float* scale_base,
    const void* const* src_ptrs,
    void* const* dst_ptrs,
    void* const* scale_ptrs,
    const void* src_slot,
    const void* dst_slot,
    const void* src_t,
    const void* dst_t,
    int data_dtype,
    int idx_dtype,
    int has_t,
    int strict_finite,
    int64_t L,
    int64_t n_ops,
    int64_t H_kv,
    int64_t T_copy,
    int64_t S,
    int64_t group_size,
    int64_t n_groups,
    Strides6 ss_st,
    Strides6 ds_st,
    Strides6 sc_st,
    int32_t* err_out
) {
    const int64_t l = blockIdx.z;
    const int64_t op_i = blockIdx.y;
    if (l >= L || op_i >= n_ops) return;

    int64_t ss = 0, ds = 0, st = 0, dt = 0;
    if (is_sentinel_op(src_slot, dst_slot, src_t, dst_t, idx_dtype, has_t, op_i, ss, ds, st, dt)) {
        return;
    }

    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t g_global_start = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;
    const int64_t g_stride = static_cast<int64_t>(gridDim.x) * warps_per_block;
    const int64_t total_groups = H_kv * T_copy * S * n_groups;

    const void* s_layer = USE_PTRS
        ? src_ptrs[l]
        : static_cast<const char*>(src_base) + l * ss_st.s[0] * elem_size_bytes(data_dtype);
    int8_t* d_layer = USE_PTRS
        ? static_cast<int8_t*>(dst_ptrs[l])
        : dst_base + l * ds_st.s[0];
    float* sc_layer = USE_PTRS
        ? static_cast<float*>(scale_ptrs[l])
        : scale_base + l * sc_st.s[0];

    const bool fast_d = (ss_st.s[5] == 1 && ds_st.s[5] == 1);

    for (int64_t gi = g_global_start; gi < total_groups; gi += g_stride) {
        int64_t rem = gi;
        const int64_t g = rem % n_groups; rem /= n_groups;
        const int64_t s_idx = rem % S; rem /= S;
        const int64_t t_loc = rem % T_copy;
        const int64_t h = rem / T_copy;
        const int64_t t_src_idx = has_t ? st : t_loc;
        const int64_t t_dst_idx = has_t ? dt : t_loc;
        const int64_t d0 = g * group_size;

        const int64_t s_row_off = ss * ss_st.s[1] + h * ss_st.s[2] + t_src_idx * ss_st.s[3] + s_idx * ss_st.s[4];
        const int64_t d_row_off = ds * ds_st.s[1] + h * ds_st.s[2] + t_dst_idx * ds_st.s[3] + s_idx * ds_st.s[4];
        const int64_t sc_off = ds * sc_st.s[1] + h * sc_st.s[2] + t_dst_idx * sc_st.s[3] + s_idx * sc_st.s[4] + g * sc_st.s[5];

        float local_max = 0.0f;
        int local_nan = 0;
        int local_inf = 0;

        for (int64_t j = lane; j < group_size; j += 32) {
            const int64_t d = d0 + j;
            const int64_t soff = s_row_off + (fast_d ? d : d * ss_st.s[5]);
            const float x = load_as_f32(s_layer, data_dtype, soff);
            if (isnan(x)) {
                local_nan = 1;
            } else if (isinf(x)) {
                local_inf = 1;
            } else {
                const float ax = fabsf(x);
                if (ax > local_max) local_max = ax;
            }
        }

        const unsigned mask = 0xffffffffu;
        const int has_nan = __any_sync(mask, local_nan);
        const int has_inf = __any_sync(mask, local_inf);

        if (has_nan || has_inf) {
            if (lane == 0) {
                if (strict_finite && err_out != nullptr) {
                    atomicOr(err_out, ERR_NON_FINITE);
                }
                sc_layer[sc_off] = has_nan
                    ? __int_as_float(0x7fc00000)
                    : __int_as_float(0x7f800000);
            }
            for (int64_t j = lane; j < group_size; j += 32) {
                const int64_t d = d0 + j;
                const int64_t doff = d_row_off + (fast_d ? d : d * ds_st.s[5]);
                int8_t q = 0;
                if (!has_nan) {
                    const int64_t soff = s_row_off + (fast_d ? d : d * ss_st.s[5]);
                    const float x = load_as_f32(s_layer, data_dtype, soff);
                    if (isinf(x)) {
                        q = (x > 0.0f) ? static_cast<int8_t>(127) : static_cast<int8_t>(-127);
                    }
                }
                d_layer[doff] = q;
            }
            continue;
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_xor_sync(mask, local_max, offset);
            if (other > local_max) local_max = other;
        }

        const float scale = (local_max > 0.0f) ? (local_max / 127.0f) : 1.0f;
        if (lane == 0) {
            sc_layer[sc_off] = scale;
        }
        const float inv_scale = 1.0f / scale;

        for (int64_t j = lane; j < group_size; j += 32) {
            const int64_t d = d0 + j;
            const int64_t soff = s_row_off + (fast_d ? d : d * ss_st.s[5]);
            const int64_t doff = d_row_off + (fast_d ? d : d * ds_st.s[5]);
            const float x = load_as_f32(s_layer, data_dtype, soff);
            const float qf = fminf(127.0f, fmaxf(-127.0f, rintf(x * inv_scale)));
            d_layer[doff] = static_cast<int8_t>(qf);
        }
    }
}

// 3b. quant_i8_sym fast path: contiguous group_size == 128.
// One warp per group, four contiguous elements per lane. Unlike the generic
// warp kernel, values are kept in registers between the amax reduction and
// quantization pass, avoiding a second global-memory read.
__device__ __forceinline__ void load4_contiguous(const char* sp, int dtype, float& x0, float& x1, float& x2, float& x3) {
    if (dtype == DTYPE_FP32) {
        if ((reinterpret_cast<uintptr_t>(sp) & 15ULL) == 0ULL) {
            const float4 v = *reinterpret_cast<const float4*>(sp);
            x0 = v.x; x1 = v.y; x2 = v.z; x3 = v.w;
        } else {
            const float* s4 = reinterpret_cast<const float*>(sp);
            x0 = s4[0]; x1 = s4[1]; x2 = s4[2]; x3 = s4[3];
        }
    } else if ((reinterpret_cast<uintptr_t>(sp) & 7ULL) == 0ULL) {
        const ushort4 v = *reinterpret_cast<const ushort4*>(sp);
        if (dtype == DTYPE_FP16) {
            x0 = __half2float(__ushort_as_half(v.x));
            x1 = __half2float(__ushort_as_half(v.y));
            x2 = __half2float(__ushort_as_half(v.z));
            x3 = __half2float(__ushort_as_half(v.w));
        } else {
            x0 = __bfloat162float(__ushort_as_bfloat16(v.x));
            x1 = __bfloat162float(__ushort_as_bfloat16(v.y));
            x2 = __bfloat162float(__ushort_as_bfloat16(v.z));
            x3 = __bfloat162float(__ushort_as_bfloat16(v.w));
        }
    } else if (dtype == DTYPE_FP16) {
        const __half* s4 = reinterpret_cast<const __half*>(sp);
        x0 = __half2float(s4[0]); x1 = __half2float(s4[1]);
        x2 = __half2float(s4[2]); x3 = __half2float(s4[3]);
    } else {
        const __nv_bfloat16* s4 = reinterpret_cast<const __nv_bfloat16*>(sp);
        x0 = __bfloat162float(s4[0]); x1 = __bfloat162float(s4[1]);
        x2 = __bfloat162float(s4[2]); x3 = __bfloat162float(s4[3]);
    }
}

__device__ __forceinline__ void store4_packed_i8(int8_t* dp, int q0, int q1, int q2, int q3) {
    const uint32_t packed = static_cast<uint32_t>(static_cast<uint8_t>(q0)) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
    if ((reinterpret_cast<uintptr_t>(dp) & 3ULL) == 0ULL) {
        *reinterpret_cast<uint32_t*>(dp) = packed;
    } else {
        dp[0] = static_cast<int8_t>(q0); dp[1] = static_cast<int8_t>(q1);
        dp[2] = static_cast<int8_t>(q2); dp[3] = static_cast<int8_t>(q3);
    }
}

template <bool USE_PTRS>
__global__ void k_quant_i8_sym_g128_fast(
    const void* src_base,
    int8_t* dst_base,
    float* scale_base,
    const void* const* src_ptrs,
    void* const* dst_ptrs,
    void* const* scale_ptrs,
    const void* src_slot,
    const void* dst_slot,
    const void* src_t,
    const void* dst_t,
    int data_dtype,
    int idx_dtype,
    int has_t,
    int strict_finite,
    int64_t L,
    int64_t n_ops,
    int64_t H_kv,
    int64_t T_copy,
    int64_t S,
    int64_t n_groups,
    Strides6 ss_st,
    Strides6 ds_st,
    Strides6 sc_st,
    int32_t* err_out
) {
    const int64_t l = blockIdx.z;
    const int64_t op_i = blockIdx.y;
    if (l >= L || op_i >= n_ops) return;

    int64_t ss = 0, ds = 0, st = 0, dt = 0;
    if (is_sentinel_op(src_slot, dst_slot, src_t, dst_t, idx_dtype, has_t, op_i, ss, ds, st, dt)) {
        return;
    }

    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t g_global_start = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;
    const int64_t g_stride = static_cast<int64_t>(gridDim.x) * warps_per_block;
    const int64_t total_groups = H_kv * T_copy * S * n_groups;

    const void* s_layer = USE_PTRS
        ? src_ptrs[l]
        : static_cast<const char*>(src_base) + l * ss_st.s[0] * elem_size_bytes(data_dtype);
    int8_t* d_layer = USE_PTRS
        ? static_cast<int8_t*>(dst_ptrs[l])
        : dst_base + l * ds_st.s[0];
    float* sc_layer = USE_PTRS
        ? static_cast<float*>(scale_ptrs[l])
        : scale_base + l * sc_st.s[0];

    for (int64_t gi = g_global_start; gi < total_groups; gi += g_stride) {
        int64_t rem = gi;
        const int64_t g = rem % n_groups; rem /= n_groups;
        const int64_t s_idx = rem % S; rem /= S;
        const int64_t t_loc = rem % T_copy;
        const int64_t h = rem / T_copy;
        const int64_t t_src_idx = has_t ? st : t_loc;
        const int64_t t_dst_idx = has_t ? dt : t_loc;
        const int64_t d0 = g * 128;

        const int64_t s_row_off = ss * ss_st.s[1] + h * ss_st.s[2] + t_src_idx * ss_st.s[3] + s_idx * ss_st.s[4];
        const int64_t d_row_off = ds * ds_st.s[1] + h * ds_st.s[2] + t_dst_idx * ds_st.s[3] + s_idx * ds_st.s[4];
        const int64_t sc_off = ds * sc_st.s[1] + h * sc_st.s[2] + t_dst_idx * sc_st.s[3] + s_idx * sc_st.s[4] + g * sc_st.s[5];

        const char* srow = static_cast<const char*>(s_layer) + (s_row_off + d0) * elem_size_bytes(data_dtype);
        int8_t* drow = d_layer + d_row_off + d0;

        float x0, x1, x2, x3;
        load4_contiguous(srow + lane * 4 * elem_size_bytes(data_dtype), data_dtype, x0, x1, x2, x3);

        const int local_nan = (isnan(x0) || isnan(x1) || isnan(x2) || isnan(x3)) ? 1 : 0;
        const int local_inf = (isinf(x0) || isinf(x1) || isinf(x2) || isinf(x3)) ? 1 : 0;
        const unsigned mask = 0xffffffffu;
        const int has_nan = __any_sync(mask, local_nan);
        const int has_inf = __any_sync(mask, local_inf);

        if (has_nan || has_inf) {
            if (lane == 0) {
                if (strict_finite && err_out != nullptr) {
                    atomicOr(err_out, ERR_NON_FINITE);
                }
                sc_layer[sc_off] = has_nan
                    ? __int_as_float(0x7fc00000)
                    : __int_as_float(0x7f800000);
            }
            int q0 = 0, q1 = 0, q2 = 0, q3 = 0;
            if (!has_nan) {
                q0 = isinf(x0) ? ((x0 > 0.0f) ? 127 : -127) : 0;
                q1 = isinf(x1) ? ((x1 > 0.0f) ? 127 : -127) : 0;
                q2 = isinf(x2) ? ((x2 > 0.0f) ? 127 : -127) : 0;
                q3 = isinf(x3) ? ((x3 > 0.0f) ? 127 : -127) : 0;
            }
            store4_packed_i8(drow + lane * 4, q0, q1, q2, q3);
            continue;
        }

        float local_max = fabsf(x0);
        local_max = fmaxf(local_max, fabsf(x1));
        local_max = fmaxf(local_max, fabsf(x2));
        local_max = fmaxf(local_max, fabsf(x3));
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(mask, local_max, offset));
        }

        const float scale = (local_max > 0.0f) ? (local_max / 127.0f) : 1.0f;
        if (lane == 0) {
            sc_layer[sc_off] = scale;
        }
        const float inv_scale = 1.0f / scale;

        const int q0 = static_cast<int>(fminf(127.0f, fmaxf(-127.0f, rintf(x0 * inv_scale))));
        const int q1 = static_cast<int>(fminf(127.0f, fmaxf(-127.0f, rintf(x1 * inv_scale))));
        const int q2 = static_cast<int>(fminf(127.0f, fmaxf(-127.0f, rintf(x2 * inv_scale))));
        const int q3 = static_cast<int>(fminf(127.0f, fmaxf(-127.0f, rintf(x3 * inv_scale))));
        store4_packed_i8(drow + lane * 4, q0, q1, q2, q3);
    }
}

__device__ __forceinline__ void store8_packed_i8(int8_t* dp, const int (&q)[8], bool aligned8) {
    if (aligned8) {
        const uint32_t w0 = static_cast<uint32_t>(static_cast<uint8_t>(q[0])) |
            (static_cast<uint32_t>(static_cast<uint8_t>(q[1])) << 8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(q[2])) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(q[3])) << 24);
        const uint32_t w1 = static_cast<uint32_t>(static_cast<uint8_t>(q[4])) |
            (static_cast<uint32_t>(static_cast<uint8_t>(q[5])) << 8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(q[6])) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(q[7])) << 24);
        *reinterpret_cast<uint2*>(dp) = make_uint2(w0, w1);
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            dp[k] = static_cast<int8_t>(q[k]);
        }
    }
}

// 3c. quant_i8_sym vec16 path: contiguous group_size == 128, fp16/bf16.
// Half-warp (16 lanes) per 128-element group (2 groups per warp), 16-byte uint4
// load (8 elements/lane), 8-byte uint2 store, and FastDiv32 index decomposition.
template <bool USE_PTRS, int DTYPE_TAG>
__global__ void k_quant_i8_sym_g128_vec16(
    const void* src_base,
    int8_t* dst_base,
    float* scale_base,
    const void* const* src_ptrs,
    void* const* dst_ptrs,
    void* const* scale_ptrs,
    const void* src_slot,
    const void* dst_slot,
    const void* src_t,
    const void* dst_t,
    int idx_dtype,
    int has_t,
    int strict_finite,
    int64_t L,
    int64_t n_ops,
    FastDiv32 div_n_groups,
    FastDiv32 div_S,
    FastDiv32 div_T_copy,
    uint32_t total_groups,
    Strides6 ss_st,
    Strides6 ds_st,
    Strides6 sc_st,
    int32_t* err_out
) {
    static_assert(DTYPE_TAG == DTYPE_FP16 || DTYPE_TAG == DTYPE_BF16,
                  "k_quant_i8_sym_g128_vec16 only supports fp16 and bf16");

    const int64_t l = blockIdx.z;
    const int64_t op_i = blockIdx.y;
    if (l >= L || op_i >= n_ops) return;

    int64_t ss = 0, ds = 0, st = 0, dt = 0;
    if (is_sentinel_op(src_slot, dst_slot, src_t, dst_t, idx_dtype, has_t, op_i, ss, ds, st, dt)) {
        return;
    }

    const int lane = threadIdx.x & 31;
    const int half_lane = threadIdx.x & 15;
    const int half_warp_in_block = threadIdx.x >> 4;
    const int half_warps_per_block = blockDim.x >> 4;
    const unsigned half_mask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;

    const uint32_t g_global_start = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(half_warps_per_block)
        + static_cast<uint32_t>(half_warp_in_block);
    const uint32_t g_stride = static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(half_warps_per_block);

    const void* s_layer = USE_PTRS
        ? src_ptrs[l]
        : static_cast<const char*>(src_base) + l * ss_st.s[0] * 2LL;
    int8_t* d_layer = USE_PTRS
        ? static_cast<int8_t*>(dst_ptrs[l])
        : dst_base + l * ds_st.s[0];
    float* sc_layer = USE_PTRS
        ? static_cast<float*>(scale_ptrs[l])
        : scale_base + l * sc_st.s[0];

    const bool s_aligned16 = !USE_PTRS || ((reinterpret_cast<uintptr_t>(s_layer) & 15ULL) == 0ULL);
    const bool d_aligned8  = !USE_PTRS || ((reinterpret_cast<uintptr_t>(d_layer) & 7ULL) == 0ULL);

    for (uint64_t gi64 = g_global_start; gi64 < static_cast<uint64_t>(total_groups); gi64 += g_stride) {
        uint32_t rem1 = 0u, rem2 = 0u;
        uint32_t g = 0u, s_idx = 0u, t_loc = 0u, h = 0u;
        div_n_groups.divmod(static_cast<uint32_t>(gi64), rem1, g);
        div_S.divmod(rem1, rem2, s_idx);
        div_T_copy.divmod(rem2, h, t_loc);

        const int64_t t_src_idx = has_t ? st : static_cast<int64_t>(t_loc);
        const int64_t t_dst_idx = has_t ? dt : static_cast<int64_t>(t_loc);
        const int64_t d0 = static_cast<int64_t>(g) * 128LL;

        const int64_t s_row_off = ss * ss_st.s[1] + static_cast<int64_t>(h) * ss_st.s[2]
            + t_src_idx * ss_st.s[3] + static_cast<int64_t>(s_idx) * ss_st.s[4];
        const int64_t d_row_off = ds * ds_st.s[1] + static_cast<int64_t>(h) * ds_st.s[2]
            + t_dst_idx * ds_st.s[3] + static_cast<int64_t>(s_idx) * ds_st.s[4];
        const int64_t sc_off = ds * sc_st.s[1] + static_cast<int64_t>(h) * sc_st.s[2]
            + t_dst_idx * sc_st.s[3] + static_cast<int64_t>(s_idx) * sc_st.s[4]
            + static_cast<int64_t>(g) * sc_st.s[5];

        const char* sp = static_cast<const char*>(s_layer)
            + (s_row_off + d0 + static_cast<int64_t>(half_lane) * 8LL) * 2LL;
        int8_t* dp = d_layer + d_row_off + d0 + static_cast<int64_t>(half_lane) * 8LL;

        float x[8];
        if (s_aligned16) {
            const uint4 v = *reinterpret_cast<const uint4*>(sp);
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f2;
                if constexpr (DTYPE_TAG == DTYPE_FP16) {
                    __half2 h2;
                    std::memcpy(&h2, &words[k], sizeof(h2));
                    f2 = __half22float2(h2);
                } else {
                    __nv_bfloat162 b2;
                    std::memcpy(&b2, &words[k], sizeof(b2));
                    f2 = __bfloat1622float2(b2);
                }
                x[2 * k]     = f2.x;
                x[2 * k + 1] = f2.y;
            }
        } else if constexpr (DTYPE_TAG == DTYPE_FP16) {
            const __half* s8 = reinterpret_cast<const __half*>(sp);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                x[k] = __half2float(s8[k]);
            }
        } else {
            const __nv_bfloat16* s8 = reinterpret_cast<const __nv_bfloat16*>(sp);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                x[k] = __bfloat162float(s8[k]);
            }
        }

        int local_nan = 0;
        int local_inf = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            local_nan |= isnan(x[k]) ? 1 : 0;
            local_inf |= isinf(x[k]) ? 1 : 0;
        }
        const int has_nan = __any_sync(half_mask, local_nan);
        const int has_inf = __any_sync(half_mask, local_inf);

        if (has_nan || has_inf) {
            if (half_lane == 0) {
                if (strict_finite && err_out != nullptr) {
                    atomicOr(err_out, ERR_NON_FINITE);
                }
                sc_layer[sc_off] = has_nan
                    ? __int_as_float(0x7fc00000)
                    : __int_as_float(0x7f800000);
            }
            int q[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (has_nan) {
                    q[k] = 0;
                } else {
                    q[k] = isinf(x[k]) ? ((x[k] > 0.0f) ? 127 : -127) : 0;
                }
            }
            store8_packed_i8(dp, q, d_aligned8);
            continue;
        }

        float local_max = fabsf(x[0]);
        #pragma unroll
        for (int k = 1; k < 8; ++k) {
            local_max = fmaxf(local_max, fabsf(x[k]));
        }
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(half_mask, local_max, offset));
        }

        const float scale = (local_max > 0.0f) ? (local_max / 127.0f) : 1.0f;
        if (half_lane == 0) {
            sc_layer[sc_off] = scale;
        }
        const float inv_scale = 1.0f / scale;

        int q[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            q[k] = static_cast<int>(fminf(127.0f, fmaxf(-127.0f, rintf(x[k] * inv_scale))));
        }
        store8_packed_i8(dp, q, d_aligned8);
    }
}

template <bool USE_PTRS>
__global__ void k_quant_i8_sym_small_group(
    const void* src_base,
    int8_t* dst_base,
    float* scale_base,
    const void* const* src_ptrs,
    void* const* dst_ptrs,
    void* const* scale_ptrs,
    const void* src_slot,
    const void* dst_slot,
    const void* src_t,
    const void* dst_t,
    int data_dtype,
    int idx_dtype,
    int has_t,
    int strict_finite,
    int64_t L,
    int64_t n_ops,
    int64_t H_kv,
    int64_t T_copy,
    int64_t S,
    int64_t group_size,
    int64_t n_groups,
    Strides6 ss_st,
    Strides6 ds_st,
    Strides6 sc_st,
    int32_t* err_out
) {
    const int64_t l = blockIdx.z;
    const int64_t op_i = blockIdx.y;
    if (l >= L || op_i >= n_ops) return;

    int64_t ss = 0, ds = 0, st = 0, dt = 0;
    if (is_sentinel_op(src_slot, dst_slot, src_t, dst_t, idx_dtype, has_t, op_i, ss, ds, st, dt)) {
        return;
    }

    const int64_t total_groups = H_kv * T_copy * S * n_groups;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    const void* s_layer = USE_PTRS
        ? src_ptrs[l]
        : static_cast<const char*>(src_base) + l * ss_st.s[0] * elem_size_bytes(data_dtype);
    int8_t* d_layer = USE_PTRS
        ? static_cast<int8_t*>(dst_ptrs[l])
        : dst_base + l * ds_st.s[0];
    float* sc_layer = USE_PTRS
        ? static_cast<float*>(scale_ptrs[l])
        : scale_base + l * sc_st.s[0];

    for (int64_t gi = tid; gi < total_groups; gi += stride) {
        int64_t rem = gi;
        const int64_t g = rem % n_groups; rem /= n_groups;
        const int64_t s_idx = rem % S; rem /= S;
        const int64_t t_loc = rem % T_copy;
        const int64_t h = rem / T_copy;
        const int64_t t_src_idx = has_t ? st : t_loc;
        const int64_t t_dst_idx = has_t ? dt : t_loc;
        const int64_t d0 = g * group_size;

        const int64_t s_row_off = ss * ss_st.s[1] + h * ss_st.s[2] + t_src_idx * ss_st.s[3] + s_idx * ss_st.s[4];
        const int64_t d_row_off = ds * ds_st.s[1] + h * ds_st.s[2] + t_dst_idx * ds_st.s[3] + s_idx * ds_st.s[4];
        const int64_t sc_off = ds * sc_st.s[1] + h * sc_st.s[2] + t_dst_idx * sc_st.s[3] + s_idx * sc_st.s[4] + g * sc_st.s[5];

        float absmax = 0.0f;
        int has_nan = 0;
        int has_inf = 0;
        for (int64_t j = 0; j < group_size; ++j) {
            const float x = load_as_f32(s_layer, data_dtype, s_row_off + (d0 + j) * ss_st.s[5]);
            if (isnan(x)) {
                has_nan = 1;
            } else if (isinf(x)) {
                has_inf = 1;
            } else {
                const float ax = fabsf(x);
                if (ax > absmax) absmax = ax;
            }
        }
        if (has_nan || has_inf) {
            if (strict_finite && err_out != nullptr) atomicOr(err_out, ERR_NON_FINITE);
            sc_layer[sc_off] = has_nan ? __int_as_float(0x7fc00000) : __int_as_float(0x7f800000);
            for (int64_t j = 0; j < group_size; ++j) {
                int8_t q = 0;
                if (!has_nan) {
                    const float x = load_as_f32(s_layer, data_dtype, s_row_off + (d0 + j) * ss_st.s[5]);
                    if (isinf(x)) q = (x > 0.0f) ? 127 : -127;
                }
                d_layer[d_row_off + (d0 + j) * ds_st.s[5]] = q;
            }
            continue;
        }
        const float scale = (absmax > 0.0f) ? (absmax / 127.0f) : 1.0f;
        sc_layer[sc_off] = scale;
        const float inv_scale = 1.0f / scale;
        for (int64_t j = 0; j < group_size; ++j) {
            const float x = load_as_f32(s_layer, data_dtype, s_row_off + (d0 + j) * ss_st.s[5]);
            const float qf = fminf(127.0f, fmaxf(-127.0f, rintf(x * inv_scale)));
            d_layer[d_row_off + (d0 + j) * ds_st.s[5]] = static_cast<int8_t>(qf);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. dequant_i8_sym: one thread per element (scale read hits L1/uniform cache)
// ---------------------------------------------------------------------------
template <bool USE_PTRS>
__global__ void k_dequant_i8_sym(
    const int8_t* src_base,
    void* dst_base,
    const float* scale_base,
    const void* const* src_ptrs,
    void* const* dst_ptrs,
    const void* const* scale_ptrs,
    const void* src_slot,
    const void* dst_slot,
    const void* src_t,
    const void* dst_t,
    int data_dtype,
    int idx_dtype,
    int has_t,
    int64_t L,
    int64_t n_ops,
    int64_t H_kv,
    int64_t T_copy,
    int64_t S,
    int64_t D,
    int64_t group_size,
    Strides6 ss_st,
    Strides6 ds_st,
    Strides6 sc_st
) {
    const int64_t l = blockIdx.z;
    const int64_t op_i = blockIdx.y;
    if (l >= L || op_i >= n_ops) return;

    int64_t ss = 0, ds = 0, st = 0, dt = 0;
    if (is_sentinel_op(src_slot, dst_slot, src_t, dst_t, idx_dtype, has_t, op_i, ss, ds, st, dt)) {
        return;
    }

    const int8_t* s_layer = USE_PTRS
        ? static_cast<const int8_t*>(src_ptrs[l])
        : src_base + l * ss_st.s[0];
    void* d_layer = USE_PTRS
        ? dst_ptrs[l]
        : static_cast<char*>(dst_base) + l * ds_st.s[0] * elem_size_bytes(data_dtype);
    const float* sc_layer = USE_PTRS
        ? static_cast<const float*>(scale_ptrs[l])
        : scale_base + l * sc_st.s[0];

    const int64_t total = H_kv * T_copy * S * D;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t idx = tid; idx < total; idx += stride) {
        int64_t rem = idx;
        const int64_t d = rem % D; rem /= D;
        const int64_t s_idx = rem % S; rem /= S;
        const int64_t t_loc = rem % T_copy;
        const int64_t h = rem / T_copy;
        const int64_t t_src_idx = has_t ? st : t_loc;
        const int64_t t_dst_idx = has_t ? dt : t_loc;
        const int64_t g = d / group_size;

        const int64_t soff = ss * ss_st.s[1] + h * ss_st.s[2] + t_src_idx * ss_st.s[3] + s_idx * ss_st.s[4] + d * ss_st.s[5];
        const int64_t doff = ds * ds_st.s[1] + h * ds_st.s[2] + t_dst_idx * ds_st.s[3] + s_idx * ds_st.s[4] + d * ds_st.s[5];
        const int64_t sc_off = ss * sc_st.s[1] + h * sc_st.s[2] + t_src_idx * sc_st.s[3] + s_idx * sc_st.s[4] + g * sc_st.s[5];

        const float val = static_cast<float>(s_layer[soff]) * sc_layer[sc_off];
        store_from_f32(d_layer, data_dtype, doff, val);
    }
}

// ---------------------------------------------------------------------------
// 4b. Vectorized dequant_i8_sym: 16 int8 -> 16 fp16/bf16 per thread (32 B store)
// ---------------------------------------------------------------------------
template <bool USE_PTRS>
__global__ void k_dequant_i8_sym_vec16(
    const int8_t* src_base,
    void* dst_base,
    const float* scale_base,
    const void* const* src_ptrs,
    void* const* dst_ptrs,
    const void* const* scale_ptrs,
    const void* src_slot,
    const void* dst_slot,
    const void* src_t,
    const void* dst_t,
    int data_dtype,
    int idx_dtype,
    int has_t,
    int64_t L,
    int64_t n_ops,
    int64_t H_kv,
    int64_t T_copy,
    int64_t S,
    int64_t D,
    int64_t group_size,
    Strides6 ss_st,
    Strides6 ds_st,
    Strides6 sc_st
) {
    const int64_t l = blockIdx.z;
    const int64_t op_i = blockIdx.y;
    if (l >= L || op_i >= n_ops) return;

    int64_t ss = 0, ds = 0, st = 0, dt = 0;
    if (is_sentinel_op(src_slot, dst_slot, src_t, dst_t, idx_dtype, has_t, op_i, ss, ds, st, dt)) {
        return;
    }

    const int8_t* s_layer = USE_PTRS
        ? static_cast<const int8_t*>(src_ptrs[l])
        : src_base + l * ss_st.s[0];
    void* d_layer = USE_PTRS
        ? dst_ptrs[l]
        : static_cast<char*>(dst_base) + l * ds_st.s[0] * elem_size_bytes(data_dtype);
    const float* sc_layer = USE_PTRS
        ? static_cast<const float*>(scale_ptrs[l])
        : scale_base + l * sc_st.s[0];

    const int64_t d_vec = D / 16;
    const int64_t total = H_kv * T_copy * S * d_vec;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t idx = tid; idx < total; idx += stride) {
        int64_t rem = idx;
        const int64_t dv = rem % d_vec; rem /= d_vec;
        const int64_t s_idx = rem % S; rem /= S;
        const int64_t t_loc = rem % T_copy;
        const int64_t h = rem / T_copy;
        const int64_t t_src_idx = has_t ? st : t_loc;
        const int64_t t_dst_idx = has_t ? dt : t_loc;
        const int64_t d0 = dv * 16;
        const int64_t g = d0 / group_size;

        const int64_t soff = ss * ss_st.s[1] + h * ss_st.s[2] + t_src_idx * ss_st.s[3] + s_idx * ss_st.s[4] + d0;
        const int64_t doff = ds * ds_st.s[1] + h * ds_st.s[2] + t_dst_idx * ds_st.s[3] + s_idx * ds_st.s[4] + d0;
        const int64_t sc_off = ss * sc_st.s[1] + h * sc_st.s[2] + t_src_idx * sc_st.s[3] + s_idx * sc_st.s[4] + g;

        const int4 qv = *reinterpret_cast<const int4*>(s_layer + soff);
        const int8_t* qb = reinterpret_cast<const int8_t*>(&qv);
        const float scale = sc_layer[sc_off];
        uint32_t w[8];
        if (data_dtype == DTYPE_FP16) {
            for (int k = 0; k < 8; ++k) {
                const __half2 h2 = __floats2half2_rn(
                    static_cast<float>(qb[2 * k]) * scale,
                    static_cast<float>(qb[2 * k + 1]) * scale
                );
                w[k] = *reinterpret_cast<const uint32_t*>(&h2);
            }
        } else {
            for (int k = 0; k < 8; ++k) {
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                    static_cast<float>(qb[2 * k]) * scale,
                    static_cast<float>(qb[2 * k + 1]) * scale
                );
                w[k] = *reinterpret_cast<const uint32_t*>(&b2);
            }
        }
        char* dp = static_cast<char*>(d_layer) + doff * 2;
        *reinterpret_cast<uint4*>(dp) = make_uint4(w[0], w[1], w[2], w[3]);
        *reinterpret_cast<uint4*>(dp + 16) = make_uint4(w[4], w[5], w[6], w[7]);
    }
}

template <bool USE_PTRS>
int launch_impl(
    const void* src_base,
    void* dst_base,
    const void* src_scales_base,
    void* dst_scales_base,
    const void* const* src_ptrs,
    void* const* dst_ptrs,
    const void* const* src_scale_ptrs,
    void* const* dst_scale_ptrs,
    const void* src_slot,
    const void* dst_slot,
    const void* src_t,
    const void* dst_t,
    int mode,
    int data_dtype,
    int idx_dtype,
    int has_t,
    int64_t L,
    int64_t n_ops,
    int64_t H_kv,
    int64_t T_copy,
    int64_t S,
    int64_t D,
    int64_t group_size,
    const int64_t* src_strides,
    const int64_t* dst_strides,
    const int64_t* scale_strides,
    int strict_finite,
    int32_t* err_out,
    void* stream_ptr
) {
    if (mode < 0 || mode > 2 || data_dtype < 0 || data_dtype > 2 || idx_dtype < 0 || idx_dtype > 1) {
        return STATUS_BAD_ARG;
    }
    if (L < 0 || n_ops < 0 || H_kv < 0 || T_copy < 0 || S < 0 || D < 0) return STATUS_BAD_ARG;
    if (L == 0 || n_ops == 0 || H_kv == 0 || T_copy == 0 || S == 0 || D == 0) return STATUS_OK;
    if (src_slot == nullptr || dst_slot == nullptr) return STATUS_BAD_ARG;
    if (has_t && (src_t == nullptr || dst_t == nullptr)) return STATUS_BAD_ARG;
    if (src_strides == nullptr || dst_strides == nullptr) return STATUS_BAD_ARG;
    if (USE_PTRS) {
        if (src_ptrs == nullptr || dst_ptrs == nullptr) return STATUS_BAD_ARG;
    } else {
        if (src_base == nullptr || dst_base == nullptr) return STATUS_BAD_ARG;
    }
    if (mode != MODE_IDENTITY) {
        if (scale_strides == nullptr || group_size <= 0 || (D % group_size) != 0) return STATUS_BAD_ARG;
        if (mode == MODE_QUANT_I8_SYM && (USE_PTRS ? dst_scale_ptrs == nullptr : dst_scales_base == nullptr)) {
            return STATUS_BAD_ARG;
        }
        if (mode == MODE_DEQUANT_I8_SYM && (USE_PTRS ? src_scale_ptrs == nullptr : src_scales_base == nullptr)) {
            return STATUS_BAD_ARG;
        }
    }

    // Check non-negative strides and CUDA grid z/y limits (gridDim.z/y <= 65535).
    if (L > 65535 || n_ops > 65535) return STATUS_BAD_ARG;
    Strides6 ss_st{}, ds_st{}, sc_st{};
    for (int k = 0; k < 6; ++k) {
        if (src_strides[k] < 0 || dst_strides[k] < 0) return STATUS_BAD_ARG;
        ss_st.s[k] = src_strides[k];
        ds_st.s[k] = dst_strides[k];
        if (mode != MODE_IDENTITY) {
            if (scale_strides[k] < 0) return STATUS_BAD_ARG;
            sc_st.s[k] = scale_strides[k];
        }
    }

    const cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    constexpr int BLOCK = 256;
    const int64_t eb = elem_size_bytes(data_dtype);

    if (mode == MODE_IDENTITY) {
        bool vec_ok = (ss_st.s[5] == 1 && ds_st.s[5] == 1 && ((D * eb) & 15LL) == 0);
        if (vec_ok) {
            for (int k = USE_PTRS ? 1 : 0; k < 5; ++k) {
                if (((ss_st.s[k] * eb) & 15LL) != 0 || ((ds_st.s[k] * eb) & 15LL) != 0) {
                    vec_ok = false;
                    break;
                }
            }
        }
        if (vec_ok && !USE_PTRS) {
            vec_ok = is_aligned_16(src_base) && is_aligned_16(dst_base);
        }
        // Note: for USE_PTRS PyTorch CUDA allocator guarantees >=256B alignment for base pointers.
        if (vec_ok) {
            const int64_t d_vec16 = (D * eb) >> 4;
            const int64_t total_vec = H_kv * T_copy * S * d_vec16;
            const unsigned int gx = static_cast<unsigned int>(
                total_vec > 0 ? ((total_vec + BLOCK - 1) / BLOCK) : 1
            );
            const unsigned int gx_cap = (gx > 65535u) ? 65535u : gx;
            dim3 grid(gx_cap, static_cast<unsigned int>(n_ops), static_cast<unsigned int>(L));
            k_identity_vec16<USE_PTRS><<<grid, BLOCK, 0, stream>>>(
                src_base, dst_base, src_ptrs, dst_ptrs,
                src_slot, dst_slot, src_t, dst_t,
                idx_dtype, has_t, eb, L, n_ops, H_kv, T_copy, S, d_vec16, ss_st, ds_st
            );
        } else {
            const int64_t total = H_kv * T_copy * S * D;
            const unsigned int gx = static_cast<unsigned int>((total + BLOCK - 1) / BLOCK);
            const unsigned int gx_cap = (gx > 65535u) ? 65535u : gx;
            dim3 grid(gx_cap, static_cast<unsigned int>(n_ops), static_cast<unsigned int>(L));
            if (data_dtype == DTYPE_FP32) {
                k_identity_scalar<USE_PTRS, uint32_t><<<grid, BLOCK, 0, stream>>>(
                    src_base, dst_base, src_ptrs, dst_ptrs,
                    src_slot, dst_slot, src_t, dst_t,
                    idx_dtype, has_t, L, n_ops, H_kv, T_copy, S, D, ss_st, ds_st
                );
            } else {
                k_identity_scalar<USE_PTRS, uint16_t><<<grid, BLOCK, 0, stream>>>(
                    src_base, dst_base, src_ptrs, dst_ptrs,
                    src_slot, dst_slot, src_t, dst_t,
                    idx_dtype, has_t, L, n_ops, H_kv, T_copy, S, D, ss_st, ds_st
                );
            }
        }
    } else if (mode == MODE_QUANT_I8_SYM) {
        const int64_t n_groups = D / group_size;
        const int64_t total_groups = H_kv * T_copy * S * n_groups;
        if (group_size >= 32) {
            bool vec16_quant = (group_size == 128) &&
                (data_dtype == DTYPE_FP16 || data_dtype == DTYPE_BF16) &&
                (ss_st.s[5] == 1) && (ds_st.s[5] == 1) &&
                (n_groups >= 1 && n_groups <= 0xffffffffLL) &&
                (S >= 1 && S <= 0xffffffffLL) &&
                (T_copy >= 1 && T_copy <= 0xffffffffLL) &&
                (H_kv >= 1 && H_kv <= 0xffffffffLL) &&
                (total_groups >= 1 && total_groups <= 0xffffffffLL);
            if (vec16_quant) {
                for (int k = USE_PTRS ? 1 : 0; k < 5; ++k) {
                    if ((ss_st.s[k] & 7LL) != 0 || (ds_st.s[k] & 7LL) != 0) {
                        vec16_quant = false;
                        break;
                    }
                }
            }
            if (vec16_quant && !USE_PTRS) {
                vec16_quant = is_aligned_16(src_base) && is_aligned_8(dst_base);
            }

            if (vec16_quant) {
                constexpr int HALF_WARPS_PER_BLOCK = BLOCK / 16;
                const int64_t gx64 = (total_groups + HALF_WARPS_PER_BLOCK - 1) / HALF_WARPS_PER_BLOCK;
                const unsigned int gx_cap = (gx64 > 65535LL) ? 65535u : static_cast<unsigned int>(gx64);
                dim3 grid(gx_cap, static_cast<unsigned int>(n_ops), static_cast<unsigned int>(L));
                const FastDiv32 div_n_groups = make_fast_div32(static_cast<uint32_t>(n_groups));
                const FastDiv32 div_S = make_fast_div32(static_cast<uint32_t>(S));
                const FastDiv32 div_T_copy = make_fast_div32(static_cast<uint32_t>(T_copy));
                const uint32_t total_groups_u32 = static_cast<uint32_t>(total_groups);
                if (data_dtype == DTYPE_FP16) {
                    k_quant_i8_sym_g128_vec16<USE_PTRS, DTYPE_FP16><<<grid, BLOCK, 0, stream>>>(
                        src_base,
                        static_cast<int8_t*>(dst_base),
                        static_cast<float*>(dst_scales_base),
                        src_ptrs, dst_ptrs, dst_scale_ptrs,
                        src_slot, dst_slot, src_t, dst_t,
                        idx_dtype, has_t, strict_finite,
                        L, n_ops, div_n_groups, div_S, div_T_copy, total_groups_u32,
                        ss_st, ds_st, sc_st, err_out
                    );
                } else {
                    k_quant_i8_sym_g128_vec16<USE_PTRS, DTYPE_BF16><<<grid, BLOCK, 0, stream>>>(
                        src_base,
                        static_cast<int8_t*>(dst_base),
                        static_cast<float*>(dst_scales_base),
                        src_ptrs, dst_ptrs, dst_scale_ptrs,
                        src_slot, dst_slot, src_t, dst_t,
                        idx_dtype, has_t, strict_finite,
                        L, n_ops, div_n_groups, div_S, div_T_copy, total_groups_u32,
                        ss_st, ds_st, sc_st, err_out
                    );
                }
            } else {
                constexpr int WARPS_PER_BLOCK = BLOCK / 32;
                const unsigned int gx = static_cast<unsigned int>(
                    (total_groups + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK
                );
                const unsigned int gx_cap = (gx > 65535u) ? 65535u : gx;
                dim3 grid(gx_cap, static_cast<unsigned int>(n_ops), static_cast<unsigned int>(L));
                if (group_size == 128 && ss_st.s[5] == 1 && ds_st.s[5] == 1) {
                    k_quant_i8_sym_g128_fast<USE_PTRS><<<grid, BLOCK, 0, stream>>>(
                        src_base,
                        static_cast<int8_t*>(dst_base),
                        static_cast<float*>(dst_scales_base),
                        src_ptrs, dst_ptrs, dst_scale_ptrs,
                        src_slot, dst_slot, src_t, dst_t,
                        data_dtype, idx_dtype, has_t, strict_finite,
                        L, n_ops, H_kv, T_copy, S, n_groups,
                        ss_st, ds_st, sc_st, err_out
                    );
                } else {
                    k_quant_i8_sym_warp<USE_PTRS><<<grid, BLOCK, 0, stream>>>(
                        src_base,
                        static_cast<int8_t*>(dst_base),
                        static_cast<float*>(dst_scales_base),
                        src_ptrs, dst_ptrs, dst_scale_ptrs,
                        src_slot, dst_slot, src_t, dst_t,
                        data_dtype, idx_dtype, has_t, strict_finite,
                        L, n_ops, H_kv, T_copy, S, group_size, n_groups,
                        ss_st, ds_st, sc_st, err_out
                    );
                }
            }
        } else {
            const unsigned int gx = static_cast<unsigned int>((total_groups + BLOCK - 1) / BLOCK);
            const unsigned int gx_cap = (gx > 65535u) ? 65535u : gx;
            dim3 grid(gx_cap, static_cast<unsigned int>(n_ops), static_cast<unsigned int>(L));
            k_quant_i8_sym_small_group<USE_PTRS><<<grid, BLOCK, 0, stream>>>(
                src_base,
                static_cast<int8_t*>(dst_base),
                static_cast<float*>(dst_scales_base),
                src_ptrs, dst_ptrs, dst_scale_ptrs,
                src_slot, dst_slot, src_t, dst_t,
                data_dtype, idx_dtype, has_t, strict_finite,
                L, n_ops, H_kv, T_copy, S, group_size, n_groups,
                ss_st, ds_st, sc_st, err_out
            );
        }
    } else {
        bool vec_deq = (data_dtype == DTYPE_FP16 || data_dtype == DTYPE_BF16) &&
            (group_size % 16 == 0) && (D % 16 == 0) &&
            (ss_st.s[5] == 1) && (ds_st.s[5] == 1) && (sc_st.s[5] == 1) &&
            is_aligned_16(src_base) && is_aligned_16(dst_base) && is_aligned_16(src_scales_base);
        if (vec_deq) {
            const int64_t total_vec = H_kv * T_copy * S * (D / 16);
            const unsigned int gx = static_cast<unsigned int>((total_vec + BLOCK - 1) / BLOCK);
            const unsigned int gx_cap = (gx > 65535u) ? 65535u : gx;
            dim3 grid(gx_cap, static_cast<unsigned int>(n_ops), static_cast<unsigned int>(L));
            k_dequant_i8_sym_vec16<USE_PTRS><<<grid, BLOCK, 0, stream>>>(
                static_cast<const int8_t*>(src_base),
                dst_base,
                static_cast<const float*>(src_scales_base),
                src_ptrs, dst_ptrs, src_scale_ptrs,
                src_slot, dst_slot, src_t, dst_t,
                data_dtype, idx_dtype, has_t,
                L, n_ops, H_kv, T_copy, S, D, group_size,
                ss_st, ds_st, sc_st
            );
        } else {
            const int64_t total = H_kv * T_copy * S * D;
            const unsigned int gx = static_cast<unsigned int>((total + BLOCK - 1) / BLOCK);
            const unsigned int gx_cap = (gx > 65535u) ? 65535u : gx;
            dim3 grid(gx_cap, static_cast<unsigned int>(n_ops), static_cast<unsigned int>(L));
            k_dequant_i8_sym<USE_PTRS><<<grid, BLOCK, 0, stream>>>(
                static_cast<const int8_t*>(src_base),
                dst_base,
                static_cast<const float*>(src_scales_base),
                src_ptrs, dst_ptrs, src_scale_ptrs,
                src_slot, dst_slot, src_t, dst_t,
                data_dtype, idx_dtype, has_t,
                L, n_ops, H_kv, T_copy, S, D, group_size,
                ss_st, ds_st, sc_st
            );
        }
    }

    return (cudaGetLastError() == cudaSuccess) ? STATUS_OK : STATUS_CUDA_ERR;
}

} // namespace

extern "C" {

const char* kv_k1_version(void) {
    return "branchrt-k1-cuda 0.1.0 (cuda-13.0 sm_121a)";
}

int kv_k1_validate_indices(
    const void* src_slot,
    const void* dst_slot,
    const void* src_t,
    const void* dst_t,
    int idx_dtype,
    int64_t n_ops,
    int64_t n_src_slots,
    int64_t n_dst_slots,
    int64_t t_src,
    int64_t t_dst,
    int has_t,
    int check_alias,
    int32_t* err_out,
    void* stream_ptr
) {
    if (n_ops <= 0) return STATUS_OK;
    if (n_ops > 8192) return STATUS_VALIDATOR_LIMIT;
    if (src_slot == nullptr || dst_slot == nullptr || err_out == nullptr) return STATUS_BAD_ARG;
    if (has_t && (src_t == nullptr || dst_t == nullptr)) return STATUS_BAD_ARG;
    if (idx_dtype != IDX_I32 && idx_dtype != IDX_I64) return STATUS_BAD_ARG;

    const cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    constexpr int BLOCK = 128;
    const unsigned int grid = static_cast<unsigned int>((n_ops + BLOCK - 1) / BLOCK);
    k_validate_indices<<<grid, BLOCK, 0, stream>>>(
        src_slot, dst_slot, src_t, dst_t, idx_dtype,
        n_ops, n_src_slots, n_dst_slots, t_src, t_dst,
        has_t, check_alias, err_out
    );
    return (cudaGetLastError() == cudaSuccess) ? STATUS_OK : STATUS_CUDA_ERR;
}

int kv_slot_gather_scatter_6d(
    const void* src_base,
    void* dst_base,
    const void* src_scales_base,
    void* dst_scales_base,
    const void* src_slot,
    const void* dst_slot,
    const void* src_t,
    const void* dst_t,
    int mode,
    int data_dtype,
    int idx_dtype,
    int has_t,
    int64_t L,
    int64_t n_ops,
    int64_t H_kv,
    int64_t T_copy,
    int64_t S,
    int64_t D,
    int64_t group_size,
    const int64_t* src_strides,
    const int64_t* dst_strides,
    const int64_t* scale_strides,
    int strict_finite,
    int32_t* err_out,
    void* stream_ptr
) {
    return launch_impl<false>(
        src_base, dst_base, src_scales_base, dst_scales_base,
        nullptr, nullptr, nullptr, nullptr,
        src_slot, dst_slot, src_t, dst_t,
        mode, data_dtype, idx_dtype, has_t,
        L, n_ops, H_kv, T_copy, S, D, group_size,
        src_strides, dst_strides, scale_strides,
        strict_finite, err_out, stream_ptr
    );
}

int kv_slot_gather_scatter_ptrs(
    const void* const* src_ptrs,
    void* const* dst_ptrs,
    const void* const* src_scale_ptrs,
    void* const* dst_scale_ptrs,
    const void* src_slot,
    const void* dst_slot,
    const void* src_t,
    const void* dst_t,
    int mode,
    int data_dtype,
    int idx_dtype,
    int has_t,
    int64_t L,
    int64_t n_ops,
    int64_t H_kv,
    int64_t T_copy,
    int64_t S,
    int64_t D,
    int64_t group_size,
    const int64_t* src_strides,
    const int64_t* dst_strides,
    const int64_t* scale_strides,
    int strict_finite,
    int32_t* err_out,
    void* stream_ptr
) {
    return launch_impl<true>(
        nullptr, nullptr, nullptr, nullptr,
        src_ptrs, dst_ptrs, src_scale_ptrs, dst_scale_ptrs,
        src_slot, dst_slot, src_t, dst_t,
        mode, data_dtype, idx_dtype, has_t,
        L, n_ops, H_kv, T_copy, S, D, group_size,
        src_strides, dst_strides, scale_strides,
        strict_finite, err_out, stream_ptr
    );
}

} // extern "C"
