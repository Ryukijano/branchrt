// BranchRT fused axial RoPE + pre-rotated K ring append (CUDA C++ fallback).
// Multi-layer pointer-table launch: one CUDA launch rotates Q/K for L layers
// and writes rotated K directly into each layer's ring KV cache.
//
// Layout assumptions (checked by host wrapper/tests):
//   q[k]    : [B, Hq, Nq, D] contiguous
//   k[k]    : [B, Hkv, Nk, D] contiguous
//   q_out[k]: [B, Hq, Nq, D] contiguous
//   k_out[k]: [B, Hkv, Nk, D] contiguous (optional; may equal k? no, out-of-place)
//   cache[k]: [B, Hkv, T_cache, S, D] contiguous (optional, ring slots)
//   cos_q/sin_q: [Nq, D] (duplicated-pair tables), cos_k/sin_k: [Nk, D]
//   bias_q/bias_k: optional [B, N, D] additive bias before rotation
//   ring_pos: [B] int32 starting frame slot for new K frames (Nk = T_new*S)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int DTYPE_FP32 = 0;
constexpr int DTYPE_FP16 = 1;
// Reserved tag for callers; bf16 is the implicit else-branch in load_f32/store_f32.
[[maybe_unused]] constexpr int DTYPE_BF16 = 2;
constexpr int BLOCK = 256;

__device__ __forceinline__ float load_f32(const void* base, int dtype, int64_t off) {
    if (dtype == DTYPE_FP32) return static_cast<const float*>(base)[off];
    if (dtype == DTYPE_FP16) return __half2float(static_cast<const __half*>(base)[off]);
    return __bfloat162float(static_cast<const __nv_bfloat16*>(base)[off]);
}

__device__ __forceinline__ void store_f32(void* base, int dtype, int64_t off, float v) {
    if (dtype == DTYPE_FP32) static_cast<float*>(base)[off] = v;
    else if (dtype == DTYPE_FP16) static_cast<__half*>(base)[off] = __float2half_rn(v);
    else static_cast<__nv_bfloat16*>(base)[off] = __float2bfloat16_rn(v);
}

struct Params {
    int64_t B, Hq, Hkv, Nq, Nk, D, T_cache, S, T_new;
    int dtype;
    int64_t q_stride_b, q_stride_h, q_stride_n;
    int64_t k_stride_b, k_stride_h, k_stride_n;
    int64_t qo_stride_b, qo_stride_h, qo_stride_n;
    int64_t ko_stride_b, ko_stride_h, ko_stride_n;
    int64_t cache_stride_b, cache_stride_h, cache_stride_t, cache_stride_s;
    int64_t bias_q_stride_b, bias_q_stride_n;
    int64_t bias_k_stride_b, bias_k_stride_n;
};

__global__ void k_fused_rope_kv_ptrs(
    const void* const* q_ptrs,
    const void* const* k_ptrs,
    void* const* qout_ptrs,
    void* const* kout_ptrs,
    void* const* cache_ptrs,
    const void* cos_q,
    const void* sin_q,
    const void* cos_k,
    const void* sin_k,
    const void* bias_q,
    const void* bias_k,
    const int32_t* ring_pos,
    Params p
) {
    const int64_t l = blockIdx.z;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    const int64_t q_pairs_per_token = p.D / 2;
    const int64_t q_total = p.B * p.Hq * p.Nq * q_pairs_per_token;
    const int64_t k_total = p.B * p.Hkv * p.Nk * q_pairs_per_token;
    const int64_t total = q_total + k_total;

    const void* q_base = q_ptrs[l];
    const void* k_base = k_ptrs[l];
    void* qo_base = qout_ptrs[l];
    void* ko_base = kout_ptrs[l];
    void* cache_base = cache_ptrs ? cache_ptrs[l] : nullptr;

    for (int64_t task = tid; task < total; task += stride) {
        if (task < q_total) {
            int64_t rem = task;
            const int64_t pair = rem % q_pairs_per_token; rem /= q_pairs_per_token;
            const int64_t n = rem % p.Nq; rem /= p.Nq;
            const int64_t h = rem % p.Hq;
            const int64_t b = rem / p.Hq;
            const int64_t d0 = pair * 2;
            const int64_t xoff = b * p.q_stride_b + h * p.q_stride_h + n * p.q_stride_n + d0;
            const int64_t tab = n * p.D + d0;
            float x0 = load_f32(q_base, p.dtype, xoff);
            float x1 = load_f32(q_base, p.dtype, xoff + 1);
            if (bias_q) {
                const int64_t boff = b * p.bias_q_stride_b + n * p.bias_q_stride_n + d0;
                x0 += load_f32(bias_q, p.dtype, boff);
                x1 += load_f32(bias_q, p.dtype, boff + 1);
            }
            const float c = load_f32(cos_q, p.dtype, tab);
            const float s = load_f32(sin_q, p.dtype, tab);
            const int64_t ooff = b * p.qo_stride_b + h * p.qo_stride_h + n * p.qo_stride_n + d0;
            store_f32(qo_base, p.dtype, ooff, x0 * c - x1 * s);
            store_f32(qo_base, p.dtype, ooff + 1, x1 * c + x0 * s);
        } else {
            int64_t rem = task - q_total;
            const int64_t pair = rem % q_pairs_per_token; rem /= q_pairs_per_token;
            const int64_t n = rem % p.Nk; rem /= p.Nk;
            const int64_t h = rem % p.Hkv;
            const int64_t b = rem / p.Hkv;
            const int64_t d0 = pair * 2;
            const int64_t xoff = b * p.k_stride_b + h * p.k_stride_h + n * p.k_stride_n + d0;
            const int64_t tab = n * p.D + d0;
            float x0 = load_f32(k_base, p.dtype, xoff);
            float x1 = load_f32(k_base, p.dtype, xoff + 1);
            if (bias_k) {
                const int64_t boff = b * p.bias_k_stride_b + n * p.bias_k_stride_n + d0;
                x0 += load_f32(bias_k, p.dtype, boff);
                x1 += load_f32(bias_k, p.dtype, boff + 1);
            }
            const float c = load_f32(cos_k, p.dtype, tab);
            const float s = load_f32(sin_k, p.dtype, tab);
            const float y0 = x0 * c - x1 * s;
            const float y1 = x1 * c + x0 * s;
            if (ko_base) {
                const int64_t ooff = b * p.ko_stride_b + h * p.ko_stride_h + n * p.ko_stride_n + d0;
                store_f32(ko_base, p.dtype, ooff, y0);
                store_f32(ko_base, p.dtype, ooff + 1, y1);
            }
            if (cache_base) {
                const int32_t rp = ring_pos ? ring_pos[b] : 0;
                if (rp >= 0 && p.T_cache > 0 && p.S > 0) {
                    const int64_t frame = n / p.S;
                    const int64_t s_idx = n % p.S;
                    const int64_t slot = (static_cast<int64_t>(rp) + frame) % p.T_cache;
                    const int64_t coff = b * p.cache_stride_b + h * p.cache_stride_h
                        + slot * p.cache_stride_t + s_idx * p.cache_stride_s + d0;
                    store_f32(cache_base, p.dtype, coff, y0);
                    store_f32(cache_base, p.dtype, coff + 1, y1);
                }
            }
        }
    }
}

} // namespace

extern "C" {

const char* branchrt_axial_rope_version(void) {
    return "branchrt-fused-axial-rope-kv 0.1.0 (cuda-13.0 sm_121a)";
}

int branchrt_axial_rope_kv_launch_ptrs(
    const void* const* q_ptrs,
    const void* const* k_ptrs,
    void* const* qout_ptrs,
    void* const* kout_ptrs,
    void* const* cache_ptrs,
    const void* cos_q,
    const void* sin_q,
    const void* cos_k,
    const void* sin_k,
    const void* bias_q,
    const void* bias_k,
    const int32_t* ring_pos,
    int64_t L,
    int64_t B,
    int64_t Hq,
    int64_t Hkv,
    int64_t Nq,
    int64_t Nk,
    int64_t D,
    int64_t T_cache,
    int64_t S,
    int dtype,
    cudaStream_t stream
) {
    if (L <= 0 || B <= 0 || D <= 0 || (D & 1) != 0 || Hq <= 0 || Hkv <= 0 || Nq <= 0 || Nk <= 0) {
        return 1;
    }
    if (T_cache > 0 && (S <= 0 || Nk % S != 0)) return 2;
    Params p{};
    p.B = B; p.Hq = Hq; p.Hkv = Hkv; p.Nq = Nq; p.Nk = Nk; p.D = D;
    p.T_cache = T_cache; p.S = S; p.T_new = (S > 0) ? (Nk / S) : 0; p.dtype = dtype;
    p.q_stride_b = Hq * Nq * D; p.q_stride_h = Nq * D; p.q_stride_n = D;
    p.k_stride_b = Hkv * Nk * D; p.k_stride_h = Nk * D; p.k_stride_n = D;
    p.qo_stride_b = p.q_stride_b; p.qo_stride_h = p.q_stride_h; p.qo_stride_n = p.q_stride_n;
    p.ko_stride_b = p.k_stride_b; p.ko_stride_h = p.k_stride_h; p.ko_stride_n = p.k_stride_n;
    p.cache_stride_b = Hkv * T_cache * S * D;
    p.cache_stride_h = T_cache * S * D;
    p.cache_stride_t = S * D;
    p.cache_stride_s = D;
    p.bias_q_stride_b = Nq * D; p.bias_q_stride_n = D;
    p.bias_k_stride_b = Nk * D; p.bias_k_stride_n = D;

    const int64_t total = B * (Hq * Nq + Hkv * Nk) * (D / 2);
    const unsigned int gx = static_cast<unsigned int>((total + BLOCK - 1) / BLOCK);
    dim3 grid(gx, 1, static_cast<unsigned int>(L));
    k_fused_rope_kv_ptrs<<<grid, BLOCK, 0, stream>>>(
        q_ptrs, k_ptrs, qout_ptrs, kout_ptrs, cache_ptrs,
        cos_q, sin_q, cos_k, sin_k, bias_q, bias_k, ring_pos, p
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

} // extern "C"
