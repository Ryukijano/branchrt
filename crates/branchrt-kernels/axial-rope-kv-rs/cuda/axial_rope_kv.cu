// BranchRT fused axial RoPE + pre-rotated K ring append (CUDA C++ fallback).
// Multi-layer pointer-table launch: separates Q and K passes on the same stream,
// templated on scalar type (__half, __nv_bfloat16, float) with a 16-byte aligned
// vectorized path (4 RoPE pairs / 8 elements per thread) and scalar fallback.
//
// Layout assumptions (checked by host wrapper/tests):
//   q[k]    : [B, Hq, Nq, D] contiguous
//   k[k]    : [B, Hkv, Nk, D] contiguous
//   q_out[k]: [B, Hq, Nq, D] contiguous
//   k_out[k]: [B, Hkv, Nk, D] contiguous (optional; out-of-place)
//   cache[k]: [B, Hkv, T_cache, S, D] contiguous (optional, ring slots)
//   cos_q/sin_q: [Nq, D] (even indices used per pair), cos_k/sin_k: [Nk, D]
//   bias_q/bias_k: optional [B, N, D] additive bias before rotation
//   ring_pos: [B] int32 starting frame slot for new K frames (Nk = T_new*S)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

#define BRANCHRT_STR_IMPL(x) #x
#define BRANCHRT_STR(x) BRANCHRT_STR_IMPL(x)
#if defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__)
#define BRANCHRT_CUDA_TAG "cuda-" BRANCHRT_STR(__CUDACC_VER_MAJOR__) "." BRANCHRT_STR(__CUDACC_VER_MINOR__)
#else
#define BRANCHRT_CUDA_TAG "cuda-unknown"
#endif

namespace {

constexpr int DTYPE_FP32 = 0;
constexpr int DTYPE_FP16 = 1;
// Reserved tag for callers; bf16 is the implicit else-branch in dispatch.
[[maybe_unused]] constexpr int DTYPE_BF16 = 2;
constexpr int BLOCK = 256;

static_assert(sizeof(__half2) == 4 && sizeof(__nv_bfloat162) == 4, "vec2 types must be 4 bytes");

__host__ __device__ __forceinline__ bool is_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & static_cast<uintptr_t>(15u)) == 0u;
}

struct FastDiv32 {
    uint32_t div;
    uint32_t mul;
    uint32_t shr;
};

inline FastDiv32 make_fastdiv32(int64_t d64) {
    FastDiv32 fd{0u, 0u, 0u};
    if (d64 <= 0 || static_cast<uint64_t>(d64) > 0xffffffffULL) {
        return fd;
    }
    const uint32_t d = static_cast<uint32_t>(d64);
    fd.div = d;
    if ((d & (d - 1u)) == 0u) {
        uint32_t s = 0u;
        for (uint32_t tmp = d; tmp > 1u; tmp >>= 1u) ++s;
        fd.mul = 0u;
        fd.shr = s;
        return fd;
    }
    uint32_t s = 0u;
    uint64_t pow2 = 1ULL;
    while (pow2 < static_cast<uint64_t>(d)) {
        pow2 <<= 1;
        ++s;
    }
    const uint64_t rem = pow2 - static_cast<uint64_t>(d);
    const uint64_t m = ((1ULL << 32) * rem + static_cast<uint64_t>(d - 1u)) / static_cast<uint64_t>(d);
    fd.mul = static_cast<uint32_t>(m);
    fd.shr = s - 1u;
    return fd;
}

__device__ __forceinline__ uint32_t fastdiv_u32(uint32_t n, const FastDiv32& fd) {
    if (fd.mul == 0u) return n >> fd.shr;
    const uint32_t t = __umulhi(n, fd.mul);
    return (t + ((n - t) >> 1u)) >> fd.shr;
}

__device__ __forceinline__ void divmod_i64(
    int64_t n, const FastDiv32& fd, int64_t d64, int64_t& q, int64_t& r
) {
    if (fd.div != 0u && static_cast<uint64_t>(n) <= 0xffffffffULL) {
        const uint32_t n32 = static_cast<uint32_t>(n);
        const uint32_t q32 = fastdiv_u32(n32, fd);
        const uint32_t r32 = n32 - q32 * fd.div;
        q = static_cast<int64_t>(q32);
        r = static_cast<int64_t>(r32);
    } else {
        q = n / d64;
        r = n - q * d64;
    }
}

__device__ __forceinline__ int64_t mod_i64(
    int64_t n, const FastDiv32& fd, int64_t d64
) {
    int64_t q = 0, r = 0;
    divmod_i64(n, fd, d64, q, r);
    return r;
}

template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<float>(float v) { return v; }

template <>
__device__ __forceinline__ float to_f32<__half>(__half v) { return __half2float(v); }

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ float from_f32<float>(float v) { return v; }

template <>
__device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half_rn(v); }

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

template <typename T>
__device__ __forceinline__ void load_8_scalar(const T* ptr, float (&out)[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = to_f32(ptr[i]);
    }
}

template <typename T>
__device__ __forceinline__ void store_8_scalar(T* ptr, const float (&in)[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ptr[i] = from_f32<T>(in[i]);
    }
}

template <typename T>
struct Vec8Traits;

template <>
struct Vec8Traits<float> {
    __device__ __forceinline__ static void load(const float* ptr, float (&out)[8]) {
        const float4 v0 = *static_cast<const float4*>(static_cast<const void*>(ptr));
        const float4 v1 = *static_cast<const float4*>(static_cast<const void*>(ptr + 4));
        out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
        out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
    }

    __device__ __forceinline__ static void load_ldg(const float* ptr, float (&out)[8]) {
        const float4 v0 = __ldg(static_cast<const float4*>(static_cast<const void*>(ptr)));
        const float4 v1 = __ldg(static_cast<const float4*>(static_cast<const void*>(ptr + 4)));
        out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
        out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
    }

    __device__ __forceinline__ static void load_cos_sin_ldg(const float* ptr, float (&out)[4]) {
        const float4 v0 = __ldg(static_cast<const float4*>(static_cast<const void*>(ptr)));
        const float4 v1 = __ldg(static_cast<const float4*>(static_cast<const void*>(ptr + 4)));
        out[0] = v0.x;
        out[1] = v0.z;
        out[2] = v1.x;
        out[3] = v1.z;
    }

    __device__ __forceinline__ static void store(float* ptr, const float (&in)[8]) {
        *static_cast<float4*>(static_cast<void*>(ptr)) = make_float4(in[0], in[1], in[2], in[3]);
        *static_cast<float4*>(static_cast<void*>(ptr + 4)) = make_float4(in[4], in[5], in[6], in[7]);
    }
};

template <>
struct Vec8Traits<__half> {
    __device__ __forceinline__ static void unpack_u4(const uint4& u, float (&out)[8]) {
        __half2 h0, h1, h2, h3;
        memcpy(&h0, &u.x, sizeof(h0));
        memcpy(&h1, &u.y, sizeof(h1));
        memcpy(&h2, &u.z, sizeof(h2));
        memcpy(&h3, &u.w, sizeof(h3));
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2);
        const float2 f3 = __half22float2(h3);
        out[0] = f0.x; out[1] = f0.y;
        out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y;
        out[6] = f3.x; out[7] = f3.y;
    }

    __device__ __forceinline__ static void load(const __half* ptr, float (&out)[8]) {
        unpack_u4(*static_cast<const uint4*>(static_cast<const void*>(ptr)), out);
    }

    __device__ __forceinline__ static void load_ldg(const __half* ptr, float (&out)[8]) {
        unpack_u4(__ldg(static_cast<const uint4*>(static_cast<const void*>(ptr))), out);
    }

    __device__ __forceinline__ static void load_cos_sin_ldg(const __half* ptr, float (&out)[4]) {
        const uint4 u = __ldg(static_cast<const uint4*>(static_cast<const void*>(ptr)));
        __half2 h0, h1, h2, h3;
        memcpy(&h0, &u.x, sizeof(h0));
        memcpy(&h1, &u.y, sizeof(h1));
        memcpy(&h2, &u.z, sizeof(h2));
        memcpy(&h3, &u.w, sizeof(h3));
        out[0] = __low2float(h0);
        out[1] = __low2float(h1);
        out[2] = __low2float(h2);
        out[3] = __low2float(h3);
    }

    __device__ __forceinline__ static void store(__half* ptr, const float (&in)[8]) {
        const __half2 h0 = __floats2half2_rn(in[0], in[1]);
        const __half2 h1 = __floats2half2_rn(in[2], in[3]);
        const __half2 h2 = __floats2half2_rn(in[4], in[5]);
        const __half2 h3 = __floats2half2_rn(in[6], in[7]);
        uint4 u;
        memcpy(&u.x, &h0, sizeof(h0));
        memcpy(&u.y, &h1, sizeof(h1));
        memcpy(&u.z, &h2, sizeof(h2));
        memcpy(&u.w, &h3, sizeof(h3));
        *static_cast<uint4*>(static_cast<void*>(ptr)) = u;
    }
};

template <>
struct Vec8Traits<__nv_bfloat16> {
    __device__ __forceinline__ static void unpack_u4(const uint4& u, float (&out)[8]) {
        __nv_bfloat162 b0, b1, b2, b3;
        memcpy(&b0, &u.x, sizeof(b0));
        memcpy(&b1, &u.y, sizeof(b1));
        memcpy(&b2, &u.z, sizeof(b2));
        memcpy(&b3, &u.w, sizeof(b3));
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
        out[0] = f0.x; out[1] = f0.y;
        out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y;
        out[6] = f3.x; out[7] = f3.y;
    }

    __device__ __forceinline__ static void load(const __nv_bfloat16* ptr, float (&out)[8]) {
        unpack_u4(*static_cast<const uint4*>(static_cast<const void*>(ptr)), out);
    }

    __device__ __forceinline__ static void load_ldg(const __nv_bfloat16* ptr, float (&out)[8]) {
        unpack_u4(__ldg(static_cast<const uint4*>(static_cast<const void*>(ptr))), out);
    }

    __device__ __forceinline__ static void load_cos_sin_ldg(const __nv_bfloat16* ptr, float (&out)[4]) {
        const uint4 u = __ldg(static_cast<const uint4*>(static_cast<const void*>(ptr)));
        __nv_bfloat162 b0, b1, b2, b3;
        memcpy(&b0, &u.x, sizeof(b0));
        memcpy(&b1, &u.y, sizeof(b1));
        memcpy(&b2, &u.z, sizeof(b2));
        memcpy(&b3, &u.w, sizeof(b3));
        out[0] = __low2float(b0);
        out[1] = __low2float(b1);
        out[2] = __low2float(b2);
        out[3] = __low2float(b3);
    }

    __device__ __forceinline__ static void store(__nv_bfloat16* ptr, const float (&in)[8]) {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(in[0], in[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(in[2], in[3]);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(in[4], in[5]);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(in[6], in[7]);
        uint4 u;
        memcpy(&u.x, &b0, sizeof(b0));
        memcpy(&u.y, &b1, sizeof(b1));
        memcpy(&u.z, &b2, sizeof(b2));
        memcpy(&u.w, &b3, sizeof(b3));
        *static_cast<uint4*>(static_cast<void*>(ptr)) = u;
    }
};

__device__ __forceinline__ void rotate_vec4_pairs(
    const float (&x)[8], const float (&c)[4], const float (&s)[4], float (&y)[8]
) {
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const float x0 = x[2 * pair];
        const float x1 = x[2 * pair + 1];
        y[2 * pair]     = x0 * c[pair] - x1 * s[pair];
        y[2 * pair + 1] = x1 * c[pair] + x0 * s[pair];
    }
}

struct QParams {
    int64_t L, B, H, N, D;
    int64_t stride_b, stride_h;
    int64_t bias_stride_b;
    int64_t chunks;
    int64_t nx_total;
    int64_t bh_total;
    FastDiv32 fd_H;
    FastDiv32 fd_chunks;
};

struct KParams {
    int64_t L, B, H, N, D;
    int64_t stride_b, stride_h;
    int64_t bias_stride_b;
    int64_t T_cache, S, T_new;
    int64_t cache_stride_b, cache_stride_h, cache_stride_t, cache_stride_s;
    int64_t chunks;
    int64_t nx_total;
    int64_t bh_total;
    FastDiv32 fd_H;
    FastDiv32 fd_chunks;
    FastDiv32 fd_S;
    FastDiv32 fd_Tcache;
};

__device__ __forceinline__ int64_t compute_cache_off(
    const KParams& p, int64_t cache_bh_off, int64_t single_slot_off, int32_t rp, int64_t n, int64_t d0
) {
    if (p.T_new == 1) {
        return cache_bh_off + single_slot_off + n * p.cache_stride_s + d0;
    }
    int64_t frame = 0, s_idx = 0;
    divmod_i64(n, p.fd_S, p.S, frame, s_idx);
    const int64_t slot = mod_i64(static_cast<int64_t>(rp) + frame, p.fd_Tcache, p.T_cache);
    return cache_bh_off + slot * p.cache_stride_t + s_idx * p.cache_stride_s + d0;
}

template <typename T, bool Vec8>
__global__ void k_axial_rope_q(
    const void* const* q_ptrs,
    void* const* qout_ptrs,
    const void* cos_q,
    const void* sin_q,
    const void* bias_q,
    QParams p
) {
    const T* cos_t = static_cast<const T*>(cos_q);
    const T* sin_t = static_cast<const T*>(sin_q);
    const T* bias_t = static_cast<const T*>(bias_q);

    for (int64_t l = static_cast<int64_t>(blockIdx.z); l < p.L; l += static_cast<int64_t>(gridDim.z)) {
        const T* q_base = static_cast<const T*>(q_ptrs[l]);
        T* qo_base = static_cast<T*>(qout_ptrs[l]);
        [[maybe_unused]] const bool layer_vec = Vec8 && is_aligned16(q_base) && is_aligned16(qo_base);

        for (int64_t bh = static_cast<int64_t>(blockIdx.y); bh < p.bh_total; bh += static_cast<int64_t>(gridDim.y)) {
            int64_t b = 0, h = 0;
            divmod_i64(bh, p.fd_H, p.H, b, h);
            const int64_t bh_off = b * p.stride_b + h * p.stride_h;
            const int64_t b_bias_off = b * p.bias_stride_b;

            for (int64_t idx = static_cast<int64_t>(blockIdx.x) * BLOCK + static_cast<int64_t>(threadIdx.x);
                 idx < p.nx_total;
                 idx += static_cast<int64_t>(gridDim.x) * BLOCK) {
                int64_t n = 0, chunk = 0;
                divmod_i64(idx, p.fd_chunks, p.chunks, n, chunk);

                if constexpr (Vec8) {
                    const int64_t d0 = chunk * 8;
                    const int64_t xoff = bh_off + n * p.D + d0;
                    const int64_t tab = n * p.D + d0;
                    float x[8];
                    if (layer_vec) {
                        Vec8Traits<T>::load(q_base + xoff, x);
                    } else {
                        load_8_scalar(q_base + xoff, x);
                    }
                    if (bias_t) {
                        float bv[8];
                        Vec8Traits<T>::load_ldg(bias_t + b_bias_off + tab, bv);
                        #pragma unroll
                        for (int elem = 0; elem < 8; ++elem) x[elem] += bv[elem];
                    }
                    float c[4], s[4], y[8];
                    Vec8Traits<T>::load_cos_sin_ldg(cos_t + tab, c);
                    Vec8Traits<T>::load_cos_sin_ldg(sin_t + tab, s);
                    rotate_vec4_pairs(x, c, s, y);
                    if (layer_vec) {
                        Vec8Traits<T>::store(qo_base + xoff, y);
                    } else {
                        store_8_scalar(qo_base + xoff, y);
                    }
                } else {
                    const int64_t d0 = chunk * 2;
                    const int64_t xoff = bh_off + n * p.D + d0;
                    const int64_t tab = n * p.D + d0;
                    float x0 = to_f32(q_base[xoff]);
                    float x1 = to_f32(q_base[xoff + 1]);
                    if (bias_t) {
                        const int64_t boff = b_bias_off + tab;
                        x0 += to_f32(__ldg(bias_t + boff));
                        x1 += to_f32(__ldg(bias_t + boff + 1));
                    }
                    const float c = to_f32(__ldg(cos_t + tab));
                    const float s = to_f32(__ldg(sin_t + tab));
                    qo_base[xoff]     = from_f32<T>(x0 * c - x1 * s);
                    qo_base[xoff + 1] = from_f32<T>(x1 * c + x0 * s);
                }
            }
        }
    }
}

template <typename T, bool Vec8>
__global__ void k_axial_rope_k(
    const void* const* k_ptrs,
    void* const* kout_ptrs,
    void* const* cache_ptrs,
    const void* cos_k,
    const void* sin_k,
    const void* bias_k,
    const int32_t* ring_pos,
    KParams p
) {
    const T* cos_t = static_cast<const T*>(cos_k);
    const T* sin_t = static_cast<const T*>(sin_k);
    const T* bias_t = static_cast<const T*>(bias_k);

    for (int64_t l = static_cast<int64_t>(blockIdx.z); l < p.L; l += static_cast<int64_t>(gridDim.z)) {
        const T* k_base = static_cast<const T*>(k_ptrs[l]);
        T* ko_base = kout_ptrs ? static_cast<T*>(kout_ptrs[l]) : nullptr;
        T* cache_base = cache_ptrs ? static_cast<T*>(cache_ptrs[l]) : nullptr;

        const bool write_cache_layer = (cache_base != nullptr) && (p.T_cache > 0) && (p.S > 0);
        [[maybe_unused]] const bool k_vec = Vec8 && is_aligned16(k_base);
        [[maybe_unused]] const bool ko_vec = Vec8 && (ko_base != nullptr) && is_aligned16(ko_base);
        [[maybe_unused]] const bool cache_vec = Vec8 && write_cache_layer && is_aligned16(cache_base);

        for (int64_t bh = static_cast<int64_t>(blockIdx.y); bh < p.bh_total; bh += static_cast<int64_t>(gridDim.y)) {
            int64_t b = 0, h = 0;
            divmod_i64(bh, p.fd_H, p.H, b, h);
            const int64_t bh_off = b * p.stride_b + h * p.stride_h;
            const int64_t b_bias_off = b * p.bias_stride_b;

            int32_t rp = -1;
            int64_t cache_bh_off = 0;
            int64_t single_slot_off = 0;
            if (write_cache_layer) {
                rp = ring_pos ? __ldg(ring_pos + b) : 0;
                if (rp >= 0) {
                    cache_bh_off = b * p.cache_stride_b + h * p.cache_stride_h;
                    if (p.T_new == 1) {
                        const int64_t slot = mod_i64(static_cast<int64_t>(rp), p.fd_Tcache, p.T_cache);
                        single_slot_off = slot * p.cache_stride_t;
                    }
                }
            }
            const bool do_cache = write_cache_layer && (rp >= 0);

            for (int64_t idx = static_cast<int64_t>(blockIdx.x) * BLOCK + static_cast<int64_t>(threadIdx.x);
                 idx < p.nx_total;
                 idx += static_cast<int64_t>(gridDim.x) * BLOCK) {
                int64_t n = 0, chunk = 0;
                divmod_i64(idx, p.fd_chunks, p.chunks, n, chunk);

                if constexpr (Vec8) {
                    const int64_t d0 = chunk * 8;
                    const int64_t xoff = bh_off + n * p.D + d0;
                    const int64_t tab = n * p.D + d0;
                    float x[8];
                    if (k_vec) {
                        Vec8Traits<T>::load(k_base + xoff, x);
                    } else {
                        load_8_scalar(k_base + xoff, x);
                    }
                    if (bias_t) {
                        float bv[8];
                        Vec8Traits<T>::load_ldg(bias_t + b_bias_off + tab, bv);
                        #pragma unroll
                        for (int elem = 0; elem < 8; ++elem) x[elem] += bv[elem];
                    }
                    float c[4], s[4], y[8];
                    Vec8Traits<T>::load_cos_sin_ldg(cos_t + tab, c);
                    Vec8Traits<T>::load_cos_sin_ldg(sin_t + tab, s);
                    rotate_vec4_pairs(x, c, s, y);
                    if (ko_base) {
                        if (ko_vec) {
                            Vec8Traits<T>::store(ko_base + xoff, y);
                        } else {
                            store_8_scalar(ko_base + xoff, y);
                        }
                    }
                    if (do_cache) {
                        const int64_t coff = compute_cache_off(p, cache_bh_off, single_slot_off, rp, n, d0);
                        if (cache_vec) {
                            Vec8Traits<T>::store(cache_base + coff, y);
                        } else {
                            store_8_scalar(cache_base + coff, y);
                        }
                    }
                } else {
                    const int64_t d0 = chunk * 2;
                    const int64_t xoff = bh_off + n * p.D + d0;
                    const int64_t tab = n * p.D + d0;
                    float x0 = to_f32(k_base[xoff]);
                    float x1 = to_f32(k_base[xoff + 1]);
                    if (bias_t) {
                        const int64_t boff = b_bias_off + tab;
                        x0 += to_f32(__ldg(bias_t + boff));
                        x1 += to_f32(__ldg(bias_t + boff + 1));
                    }
                    const float c = to_f32(__ldg(cos_t + tab));
                    const float s = to_f32(__ldg(sin_t + tab));
                    const float y0 = x0 * c - x1 * s;
                    const float y1 = x1 * c + x0 * s;
                    if (ko_base) {
                        ko_base[xoff]     = from_f32<T>(y0);
                        ko_base[xoff + 1] = from_f32<T>(y1);
                    }
                    if (do_cache) {
                        const int64_t coff = compute_cache_off(p, cache_bh_off, single_slot_off, rp, n, d0);
                        cache_base[coff]     = from_f32<T>(y0);
                        cache_base[coff + 1] = from_f32<T>(y1);
                    }
                }
            }
        }
    }
}

inline dim3 make_grid(int64_t nx_total, int64_t bh_total, int64_t L) {
    const int64_t gx_raw = (nx_total + BLOCK - 1) / BLOCK;
    const unsigned int gx = static_cast<unsigned int>(gx_raw < 2147483647LL ? gx_raw : 2147483647LL);
    const unsigned int gy = static_cast<unsigned int>(bh_total < 65535LL ? bh_total : 65535LL);
    const unsigned int gz = static_cast<unsigned int>(L < 65535LL ? L : 65535LL);
    return dim3(gx, gy, gz);
}

template <typename T>
int launch_typed(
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
    cudaStream_t stream
) {
    const bool d_vec8 = (D & 7) == 0;
    const bool q_vec = d_vec8 && is_aligned16(cos_q) && is_aligned16(sin_q)
        && (!bias_q || is_aligned16(bias_q));
    const bool k_vec = d_vec8 && is_aligned16(cos_k) && is_aligned16(sin_k)
        && (!bias_k || is_aligned16(bias_k));

    const int64_t q_chunks = q_vec ? (D / 8) : (D / 2);
    QParams qp{};
    qp.L = L; qp.B = B; qp.H = Hq; qp.N = Nq; qp.D = D;
    qp.stride_b = Hq * Nq * D;
    qp.stride_h = Nq * D;
    qp.bias_stride_b = Nq * D;
    qp.chunks = q_chunks;
    qp.nx_total = Nq * q_chunks;
    qp.bh_total = B * Hq;
    qp.fd_H = make_fastdiv32(Hq);
    qp.fd_chunks = make_fastdiv32(q_chunks);

    const dim3 q_grid = make_grid(qp.nx_total, qp.bh_total, L);
    if (q_vec) {
        k_axial_rope_q<T, true><<<q_grid, BLOCK, 0, stream>>>(
            q_ptrs, qout_ptrs, cos_q, sin_q, bias_q, qp);
    } else {
        k_axial_rope_q<T, false><<<q_grid, BLOCK, 0, stream>>>(
            q_ptrs, qout_ptrs, cos_q, sin_q, bias_q, qp);
    }
    if (cudaGetLastError() != cudaSuccess) return 3;

    const int64_t k_chunks = k_vec ? (D / 8) : (D / 2);
    KParams kp{};
    kp.L = L; kp.B = B; kp.H = Hkv; kp.N = Nk; kp.D = D;
    kp.stride_b = Hkv * Nk * D;
    kp.stride_h = Nk * D;
    kp.bias_stride_b = Nk * D;
    kp.T_cache = T_cache;
    kp.S = S;
    kp.T_new = (S > 0) ? (Nk / S) : 0;
    kp.cache_stride_b = Hkv * T_cache * S * D;
    kp.cache_stride_h = T_cache * S * D;
    kp.cache_stride_t = S * D;
    kp.cache_stride_s = D;
    kp.chunks = k_chunks;
    kp.nx_total = Nk * k_chunks;
    kp.bh_total = B * Hkv;
    kp.fd_H = make_fastdiv32(Hkv);
    kp.fd_chunks = make_fastdiv32(k_chunks);
    kp.fd_S = make_fastdiv32(S > 0 ? S : 1);
    kp.fd_Tcache = make_fastdiv32(T_cache > 0 ? T_cache : 1);

    const dim3 k_grid = make_grid(kp.nx_total, kp.bh_total, L);
    if (k_vec) {
        k_axial_rope_k<T, true><<<k_grid, BLOCK, 0, stream>>>(
            k_ptrs, kout_ptrs, cache_ptrs, cos_k, sin_k, bias_k, ring_pos, kp);
    } else {
        k_axial_rope_k<T, false><<<k_grid, BLOCK, 0, stream>>>(
            k_ptrs, kout_ptrs, cache_ptrs, cos_k, sin_k, bias_k, ring_pos, kp);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

} // namespace

extern "C" {

const char* branchrt_axial_rope_version(void) {
    return "branchrt-fused-axial-rope-kv 0.1.0 (" BRANCHRT_CUDA_TAG ")";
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

    if (dtype == DTYPE_FP32) {
        return launch_typed<float>(
            q_ptrs, k_ptrs, qout_ptrs, kout_ptrs, cache_ptrs,
            cos_q, sin_q, cos_k, sin_k, bias_q, bias_k, ring_pos,
            L, B, Hq, Hkv, Nq, Nk, D, T_cache, S, stream);
    }
    if (dtype == DTYPE_FP16) {
        return launch_typed<__half>(
            q_ptrs, k_ptrs, qout_ptrs, kout_ptrs, cache_ptrs,
            cos_q, sin_q, cos_k, sin_k, bias_q, bias_k, ring_pos,
            L, B, Hq, Hkv, Nq, Nk, D, T_cache, S, stream);
    }
    return launch_typed<__nv_bfloat16>(
        q_ptrs, k_ptrs, qout_ptrs, kout_ptrs, cache_ptrs,
        cos_q, sin_q, cos_k, sin_k, bias_q, bias_k, ring_pos,
        L, B, Hq, Hkv, Nq, Nk, D, T_cache, S, stream);
}

} // extern "C"
