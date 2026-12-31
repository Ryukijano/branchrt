// BranchRT fused axial RoPE + pre-rotated K ring append (CUDA C++ fallback).
// Multi-layer pointer-table launch: fuses Q and K into a single launch when
// grids are compatible, or separates Q and K passes on the same stream,
// templated on scalar type (__half, __nv_bfloat16, float) with aligned Vec2
// (float2 / __half2 / __nv_bfloat162) loads/stores and scalar fallback.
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

#define BRANCHRT_STR_IMPL(x) #x
#define BRANCHRT_STR(x) BRANCHRT_STR_IMPL(x)
#if defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__)
#define BRANCHRT_CUDA_TAG "cuda-" BRANCHRT_STR(__CUDACC_VER_MAJOR__) "." BRANCHRT_STR(__CUDACC_VER_MINOR__)
#else
#define BRANCHRT_CUDA_TAG "cuda-unknown"
#endif

#ifndef BRANCHRT_TARGET_ARCH
#define BRANCHRT_TARGET_ARCH "unknown-arch"
#endif

namespace {

constexpr int DTYPE_FP32 = 0;
constexpr int DTYPE_FP16 = 1;
// Reserved tag for callers; bf16 is the implicit else-branch in dispatch.
[[maybe_unused]] constexpr int DTYPE_BF16 = 2;
constexpr int BLOCK = 256;

static_assert(sizeof(__half2) == 4 && sizeof(__nv_bfloat162) == 4, "vec2 types must be 4 bytes");
static_assert(sizeof(float2) == 8, "float2 must be 8 bytes");

[[maybe_unused]] __host__ __device__ __forceinline__ bool is_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & static_cast<uintptr_t>(15u)) == 0u;
}

template <typename T>
__host__ __device__ __forceinline__ bool is_vec2_aligned(const void* ptr) {
    constexpr uintptr_t mask = (sizeof(T) == 4) ? static_cast<uintptr_t>(7u) : static_cast<uintptr_t>(3u);
    return (reinterpret_cast<uintptr_t>(ptr) & mask) == 0u;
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

__device__ __forceinline__ void divmod_u32(
    uint32_t n, const FastDiv32& fd, uint32_t& q, uint32_t& r
) {
    q = fastdiv_u32(n, fd);
    r = n - q * fd.div;
}

__device__ __forceinline__ uint32_t mod_u32(uint32_t n, const FastDiv32& fd) {
    const uint32_t q = fastdiv_u32(n, fd);
    return n - q * fd.div;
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
struct Vec2Traits;

template <>
struct Vec2Traits<float> {
    using Vec = float2;

    __device__ __forceinline__ static float2 load_f2(const float* ptr) {
        return *static_cast<const float2*>(static_cast<const void*>(ptr));
    }
    __device__ __forceinline__ static float2 load_f2_ldg(const float* ptr) {
        return __ldg(static_cast<const float2*>(static_cast<const void*>(ptr)));
    }
    __device__ __forceinline__ static Vec pack(float x, float y) {
        return make_float2(x, y);
    }
    __device__ __forceinline__ static void store_vec(float* ptr, Vec v) {
        *static_cast<float2*>(static_cast<void*>(ptr)) = v;
    }
    __device__ __forceinline__ static void store_scalar(float* ptr, Vec v) {
        ptr[0] = v.x;
        ptr[1] = v.y;
    }
};

template <>
struct Vec2Traits<__half> {
    using Vec = __half2;

    __device__ __forceinline__ static float2 load_f2(const __half* ptr) {
        return __half22float2(*static_cast<const __half2*>(static_cast<const void*>(ptr)));
    }
    __device__ __forceinline__ static float2 load_f2_ldg(const __half* ptr) {
        return __half22float2(__ldg(static_cast<const __half2*>(static_cast<const void*>(ptr))));
    }
    __device__ __forceinline__ static Vec pack(float x, float y) {
        return __floats2half2_rn(x, y);
    }
    __device__ __forceinline__ static void store_vec(__half* ptr, Vec v) {
        *static_cast<__half2*>(static_cast<void*>(ptr)) = v;
    }
    __device__ __forceinline__ static void store_scalar(__half* ptr, Vec v) {
        ptr[0] = __low2half(v);
        ptr[1] = __high2half(v);
    }
};

template <>
struct Vec2Traits<__nv_bfloat16> {
    using Vec = __nv_bfloat162;

    __device__ __forceinline__ static float2 load_f2(const __nv_bfloat16* ptr) {
        return __bfloat1622float2(*static_cast<const __nv_bfloat162*>(static_cast<const void*>(ptr)));
    }
    __device__ __forceinline__ static float2 load_f2_ldg(const __nv_bfloat16* ptr) {
        return __bfloat1622float2(__ldg(static_cast<const __nv_bfloat162*>(static_cast<const void*>(ptr))));
    }
    __device__ __forceinline__ static Vec pack(float x, float y) {
        return __floats2bfloat162_rn(x, y);
    }
    __device__ __forceinline__ static void store_vec(__nv_bfloat16* ptr, Vec v) {
        *static_cast<__nv_bfloat162*>(static_cast<void*>(ptr)) = v;
    }
    __device__ __forceinline__ static void store_scalar(__nv_bfloat16* ptr, Vec v) {
        ptr[0] = __low2bfloat16(v);
        ptr[1] = __high2bfloat16(v);
    }
};

template <typename T>
__device__ __forceinline__ float2 load_pair(const T* ptr) {
    if (is_vec2_aligned<T>(ptr)) {
        return Vec2Traits<T>::load_f2(ptr);
    }
    return make_float2(to_f32(ptr[0]), to_f32(ptr[1]));
}

template <typename T>
__device__ __forceinline__ float2 load_pair_ldg(const T* ptr) {
    if (is_vec2_aligned<T>(ptr)) {
        return Vec2Traits<T>::load_f2_ldg(ptr);
    }
    return make_float2(to_f32(__ldg(ptr)), to_f32(__ldg(ptr + 1)));
}

template <typename T>
__device__ __forceinline__ void store_pair_vec(T* ptr, typename Vec2Traits<T>::Vec v) {
    if (is_vec2_aligned<T>(ptr)) {
        Vec2Traits<T>::store_vec(ptr, v);
    } else {
        Vec2Traits<T>::store_scalar(ptr, v);
    }
}

struct QParams {
    int64_t stride_b, stride_h;
    int64_t bias_stride_b;
    uint32_t L, H, D;
    uint32_t chunks_mask, chunks_shift;
    uint32_t nx_total, bh_total;
    FastDiv32 fd_H;
    FastDiv32 fd_chunks;
};

struct KParams {
    int64_t stride_b, stride_h;
    int64_t bias_stride_b;
    int64_t cache_stride_b, cache_stride_h, cache_stride_t;
    uint32_t L, H, D;
    uint32_t T_cache, S, T_new;
    uint32_t chunks_mask, chunks_shift;
    uint32_t nx_total, bh_total;
    FastDiv32 fd_H;
    FastDiv32 fd_chunks;
    FastDiv32 fd_S;
    FastDiv32 fd_Tcache;
};

template <bool Pow2Chunks>
__device__ __forceinline__ void split_idx(
    uint32_t idx, uint32_t chunks_mask, uint32_t chunks_shift, const FastDiv32& fd_chunks,
    uint32_t& n, uint32_t& chunk
) {
    if constexpr (Pow2Chunks) {
        chunk = idx & chunks_mask;
        n = idx >> chunks_shift;
    } else {
        divmod_u32(idx, fd_chunks, n, chunk);
    }
}

__device__ __forceinline__ int64_t compute_cache_off(
    const KParams& p, int64_t cache_bh_off, uint32_t rp, uint32_t n, uint32_t d0
) {
    if (p.T_new == 1u) {
        const uint32_t slot = mod_u32(rp, p.fd_Tcache);
        return cache_bh_off + static_cast<int64_t>(slot) * p.cache_stride_t + static_cast<int64_t>(n) * p.D + d0;
    }
    uint32_t frame = 0u, s_idx = 0u;
    divmod_u32(n, p.fd_S, frame, s_idx);
    const uint32_t slot = mod_u32(rp + frame, p.fd_Tcache);
    return cache_bh_off + static_cast<int64_t>(slot) * p.cache_stride_t + static_cast<int64_t>(s_idx) * p.D + d0;
}

template <typename T, bool HasBias, bool Pow2Chunks>
__device__ __forceinline__ void run_q_elem(
    const void* const* __restrict__ q_ptrs,
    void* const* __restrict__ qout_ptrs,
    const T* __restrict__ cos_t,
    const T* __restrict__ sin_t,
    const T* __restrict__ bias_t,
    const QParams& p,
    uint32_t l,
    uint32_t bh,
    uint32_t idx
) {
    uint32_t b = 0u, h = 0u;
    divmod_u32(bh, p.fd_H, b, h);
    uint32_t n = 0u, chunk = 0u;
    split_idx<Pow2Chunks>(idx, p.chunks_mask, p.chunks_shift, p.fd_chunks, n, chunk);

    const uint32_t d0 = chunk * 2u;
    const int64_t tab = static_cast<int64_t>(n) * p.D + d0;
    const int64_t xoff = static_cast<int64_t>(b) * p.stride_b + static_cast<int64_t>(h) * p.stride_h + tab;
    const T* q_base = static_cast<const T*>(q_ptrs[l]);
    T* qo_base = static_cast<T*>(qout_ptrs[l]);

    float2 xf = load_pair(q_base + xoff);
    if constexpr (HasBias) {
        const float2 bf = load_pair_ldg(bias_t + static_cast<int64_t>(b) * p.bias_stride_b + tab);
        xf.x += bf.x;
        xf.y += bf.y;
    }
    const float c = to_f32(__ldg(cos_t + tab));
    const float s = to_f32(__ldg(sin_t + tab));
    const auto yv = Vec2Traits<T>::pack(xf.x * c - xf.y * s, xf.y * c + xf.x * s);
    store_pair_vec(qo_base + xoff, yv);
}

template <typename T, bool HasBias, bool HasKOut, bool Pow2Chunks>
__device__ __forceinline__ void run_k_elem(
    const void* const* __restrict__ k_ptrs,
    void* const* __restrict__ kout_ptrs,
    void* const* __restrict__ cache_ptrs,
    const T* __restrict__ cos_t,
    const T* __restrict__ sin_t,
    const T* __restrict__ bias_t,
    const int32_t* __restrict__ ring_pos,
    const KParams& p,
    uint32_t l,
    uint32_t bh,
    uint32_t idx
) {
    uint32_t b = 0u, h = 0u;
    divmod_u32(bh, p.fd_H, b, h);
    uint32_t n = 0u, chunk = 0u;
    split_idx<Pow2Chunks>(idx, p.chunks_mask, p.chunks_shift, p.fd_chunks, n, chunk);

    const uint32_t d0 = chunk * 2u;
    const int64_t tab = static_cast<int64_t>(n) * p.D + d0;
    const int64_t xoff = static_cast<int64_t>(b) * p.stride_b + static_cast<int64_t>(h) * p.stride_h + tab;
    const T* k_base = static_cast<const T*>(k_ptrs[l]);

    float2 xf = load_pair(k_base + xoff);
    if constexpr (HasBias) {
        const float2 bf = load_pair_ldg(bias_t + static_cast<int64_t>(b) * p.bias_stride_b + tab);
        xf.x += bf.x;
        xf.y += bf.y;
    }
    const float c = to_f32(__ldg(cos_t + tab));
    const float s = to_f32(__ldg(sin_t + tab));
    const auto yv = Vec2Traits<T>::pack(xf.x * c - xf.y * s, xf.y * c + xf.x * s);

    if constexpr (HasKOut) {
        T* ko_base = static_cast<T*>(kout_ptrs[l]);
        if (ko_base) {
            store_pair_vec(ko_base + xoff, yv);
        }
    }
    if (cache_ptrs && p.T_cache > 0u && p.S > 0u) {
        T* cache_base = static_cast<T*>(cache_ptrs[l]);
        if (cache_base) {
            const int32_t rp = ring_pos ? __ldg(ring_pos + b) : 0;
            if (rp >= 0) {
                const int64_t cache_bh_off = static_cast<int64_t>(b) * p.cache_stride_b + static_cast<int64_t>(h) * p.cache_stride_h;
                const int64_t coff = compute_cache_off(p, cache_bh_off, static_cast<uint32_t>(rp), n, d0);
                store_pair_vec(cache_base + coff, yv);
            }
        }
    }
}

template <typename T, bool HasBias, bool HasKOut, bool Pow2Chunks>
__global__ __launch_bounds__(BLOCK) void k_axial_rope_qk(
    const void* const* __restrict__ q_ptrs,
    const void* const* __restrict__ k_ptrs,
    void* const* __restrict__ qout_ptrs,
    void* const* __restrict__ kout_ptrs,
    void* const* __restrict__ cache_ptrs,
    const void* __restrict__ cos_q,
    const void* __restrict__ sin_q,
    const void* __restrict__ cos_k,
    const void* __restrict__ sin_k,
    const void* __restrict__ bias_q,
    const void* __restrict__ bias_k,
    const int32_t* __restrict__ ring_pos,
    const QParams qp,
    const KParams kp
) {
    const uint32_t idx = blockIdx.x * BLOCK + threadIdx.x;
    const uint32_t l = blockIdx.z;
    const uint32_t y = blockIdx.y;
    if (y < qp.bh_total) {
        if (idx >= qp.nx_total) return;
        run_q_elem<T, HasBias, Pow2Chunks>(
            q_ptrs, qout_ptrs,
            static_cast<const T*>(cos_q), static_cast<const T*>(sin_q),
            static_cast<const T*>(bias_q), qp, l, y, idx);
    } else {
        if (idx >= kp.nx_total) return;
        run_k_elem<T, HasBias, HasKOut, Pow2Chunks>(
            k_ptrs, kout_ptrs, cache_ptrs,
            static_cast<const T*>(cos_k), static_cast<const T*>(sin_k),
            static_cast<const T*>(bias_k), ring_pos, kp, l, y - qp.bh_total, idx);
    }
}

template <typename T, bool HasBias, bool Pow2Chunks>
__global__ __launch_bounds__(BLOCK) void k_axial_rope_q(
    const void* const* __restrict__ q_ptrs,
    void* const* __restrict__ qout_ptrs,
    const void* __restrict__ cos_q,
    const void* __restrict__ sin_q,
    const void* __restrict__ bias_q,
    const QParams p
) {
    const T* __restrict__ cos_t = static_cast<const T*>(cos_q);
    const T* __restrict__ sin_t = static_cast<const T*>(sin_q);
    const T* __restrict__ bias_t = static_cast<const T*>(bias_q);

    for (uint32_t l = blockIdx.z; l < p.L; l += gridDim.z) {
        for (uint32_t bh = blockIdx.y; bh < p.bh_total; bh += gridDim.y) {
            for (uint32_t idx = blockIdx.x * BLOCK + threadIdx.x;
                 idx < p.nx_total;
                 idx += gridDim.x * BLOCK) {
                run_q_elem<T, HasBias, Pow2Chunks>(
                    q_ptrs, qout_ptrs, cos_t, sin_t, bias_t, p, l, bh, idx);
            }
        }
    }
}

template <typename T, bool HasBias, bool HasKOut, bool Pow2Chunks>
__global__ __launch_bounds__(BLOCK) void k_axial_rope_k(
    const void* const* __restrict__ k_ptrs,
    void* const* __restrict__ kout_ptrs,
    void* const* __restrict__ cache_ptrs,
    const void* __restrict__ cos_k,
    const void* __restrict__ sin_k,
    const void* __restrict__ bias_k,
    const int32_t* __restrict__ ring_pos,
    const KParams p
) {
    const T* __restrict__ cos_t = static_cast<const T*>(cos_k);
    const T* __restrict__ sin_t = static_cast<const T*>(sin_k);
    const T* __restrict__ bias_t = static_cast<const T*>(bias_k);

    for (uint32_t l = blockIdx.z; l < p.L; l += gridDim.z) {
        for (uint32_t bh = blockIdx.y; bh < p.bh_total; bh += gridDim.y) {
            for (uint32_t idx = blockIdx.x * BLOCK + threadIdx.x;
                 idx < p.nx_total;
                 idx += gridDim.x * BLOCK) {
                run_k_elem<T, HasBias, HasKOut, Pow2Chunks>(
                    k_ptrs, kout_ptrs, cache_ptrs, cos_t, sin_t, bias_t, ring_pos, p, l, bh, idx);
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

inline void init_pow2_chunks(int64_t chunks, bool& is_pow2, uint32_t& mask, uint32_t& shift) {
    const uint32_t c = static_cast<uint32_t>(chunks);
    is_pow2 = (c > 0u) && ((c & (c - 1u)) == 0u);
    mask = is_pow2 ? (c - 1u) : 0u;
    shift = 0u;
    if (is_pow2) {
        for (uint32_t tmp = c; tmp > 1u; tmp >>= 1u) ++shift;
    }
}

template <typename T, bool HasBias, bool Pow2Chunks>
inline void launch_q_only(
    const void* const* q_ptrs, void* const* qout_ptrs,
    const void* cos_q, const void* sin_q, const void* bias_q,
    const QParams& qp, dim3 grid, cudaStream_t stream
) {
    k_axial_rope_q<T, HasBias, Pow2Chunks><<<grid, BLOCK, 0, stream>>>(
        q_ptrs, qout_ptrs, cos_q, sin_q, bias_q, qp);
}

template <typename T, bool HasBias, bool HasKOut, bool Pow2Chunks>
inline void launch_k_only(
    const void* const* k_ptrs, void* const* kout_ptrs, void* const* cache_ptrs,
    const void* cos_k, const void* sin_k, const void* bias_k, const int32_t* ring_pos,
    const KParams& kp, dim3 grid, cudaStream_t stream
) {
    k_axial_rope_k<T, HasBias, HasKOut, Pow2Chunks><<<grid, BLOCK, 0, stream>>>(
        k_ptrs, kout_ptrs, cache_ptrs, cos_k, sin_k, bias_k, ring_pos, kp);
}

template <typename T, bool HasBias, bool HasKOut, bool Pow2Chunks>
inline void launch_qk_fused(
    const void* const* q_ptrs, const void* const* k_ptrs,
    void* const* qout_ptrs, void* const* kout_ptrs, void* const* cache_ptrs,
    const void* cos_q, const void* sin_q, const void* cos_k, const void* sin_k,
    const void* bias_q, const void* bias_k, const int32_t* ring_pos,
    const QParams& qp, const KParams& kp, dim3 grid, cudaStream_t stream
) {
    k_axial_rope_qk<T, HasBias, HasKOut, Pow2Chunks><<<grid, BLOCK, 0, stream>>>(
        q_ptrs, k_ptrs, qout_ptrs, kout_ptrs, cache_ptrs,
        cos_q, sin_q, cos_k, sin_k, bias_q, bias_k, ring_pos, qp, kp);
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
    const int64_t chunks = D / 2;
    const int64_t q_nx = Nq * chunks;
    const int64_t k_nx = Nk * chunks;
    const int64_t q_bh = B * Hq;
    const int64_t k_bh = B * Hkv;
    if (static_cast<uint64_t>(L) > 0xffffffffULL ||
        static_cast<uint64_t>(D) > 0xffffffffULL ||
        static_cast<uint64_t>(q_nx) > 0xffffffffULL ||
        static_cast<uint64_t>(k_nx) > 0xffffffffULL ||
        static_cast<uint64_t>(q_bh) > 0xffffffffULL ||
        static_cast<uint64_t>(k_bh) > 0xffffffffULL ||
        static_cast<uint64_t>(T_cache) > 0xffffffffULL ||
        static_cast<uint64_t>(S) > 0xffffffffULL) {
        return 1;
    }

    bool pow2_chunks = false;
    uint32_t chunks_mask = 0u, chunks_shift = 0u;
    init_pow2_chunks(chunks, pow2_chunks, chunks_mask, chunks_shift);

    QParams qp{};
    qp.stride_b = Hq * Nq * D;
    qp.stride_h = Nq * D;
    qp.bias_stride_b = Nq * D;
    qp.L = static_cast<uint32_t>(L);
    qp.H = static_cast<uint32_t>(Hq);
    qp.D = static_cast<uint32_t>(D);
    qp.chunks_mask = chunks_mask;
    qp.chunks_shift = chunks_shift;
    qp.nx_total = static_cast<uint32_t>(q_nx);
    qp.bh_total = static_cast<uint32_t>(q_bh);
    qp.fd_H = make_fastdiv32(Hq);
    qp.fd_chunks = make_fastdiv32(chunks);

    KParams kp{};
    kp.stride_b = Hkv * Nk * D;
    kp.stride_h = Nk * D;
    kp.bias_stride_b = Nk * D;
    kp.cache_stride_b = Hkv * T_cache * S * D;
    kp.cache_stride_h = T_cache * S * D;
    kp.cache_stride_t = S * D;
    kp.L = static_cast<uint32_t>(L);
    kp.H = static_cast<uint32_t>(Hkv);
    kp.D = static_cast<uint32_t>(D);
    kp.T_cache = static_cast<uint32_t>(T_cache);
    kp.S = static_cast<uint32_t>(S);
    kp.T_new = static_cast<uint32_t>((S > 0) ? (Nk / S) : 0);
    kp.chunks_mask = chunks_mask;
    kp.chunks_shift = chunks_shift;
    kp.nx_total = static_cast<uint32_t>(k_nx);
    kp.bh_total = static_cast<uint32_t>(k_bh);
    kp.fd_H = make_fastdiv32(Hkv);
    kp.fd_chunks = make_fastdiv32(chunks);
    kp.fd_S = make_fastdiv32(S > 0 ? S : 1);
    kp.fd_Tcache = make_fastdiv32(T_cache > 0 ? T_cache : 1);

    const bool has_bq = (bias_q != nullptr);
    const bool has_bk = (bias_k != nullptr);
    const bool has_kout = (kout_ptrs != nullptr);
    const int64_t total_bh = q_bh + k_bh;
    const int64_t min_nx = (q_nx < k_nx) ? q_nx : k_nx;
    const int64_t max_nx = (q_nx > k_nx) ? q_nx : k_nx;
    const bool can_fuse = (L <= 65535LL) && (total_bh <= 65535LL) &&
                          (has_bq == has_bk) && (max_nx <= 2 * min_nx);

    if (can_fuse) {
        const dim3 qk_grid = make_grid(max_nx, total_bh, L);
        if (has_bq) {
            if (has_kout) {
                if (pow2_chunks) launch_qk_fused<T, true, true, true>(q_ptrs, k_ptrs, qout_ptrs, kout_ptrs, cache_ptrs, cos_q, sin_q, cos_k, sin_k, bias_q, bias_k, ring_pos, qp, kp, qk_grid, stream);
                else launch_qk_fused<T, true, true, false>(q_ptrs, k_ptrs, qout_ptrs, kout_ptrs, cache_ptrs, cos_q, sin_q, cos_k, sin_k, bias_q, bias_k, ring_pos, qp, kp, qk_grid, stream);
            } else {
                if (pow2_chunks) launch_qk_fused<T, true, false, true>(q_ptrs, k_ptrs, qout_ptrs, kout_ptrs, cache_ptrs, cos_q, sin_q, cos_k, sin_k, bias_q, bias_k, ring_pos, qp, kp, qk_grid, stream);
                else launch_qk_fused<T, true, false, false>(q_ptrs, k_ptrs, qout_ptrs, kout_ptrs, cache_ptrs, cos_q, sin_q, cos_k, sin_k, bias_q, bias_k, ring_pos, qp, kp, qk_grid, stream);
            }
        } else {
            if (has_kout) {
                if (pow2_chunks) launch_qk_fused<T, false, true, true>(q_ptrs, k_ptrs, qout_ptrs, kout_ptrs, cache_ptrs, cos_q, sin_q, cos_k, sin_k, bias_q, bias_k, ring_pos, qp, kp, qk_grid, stream);
                else launch_qk_fused<T, false, true, false>(q_ptrs, k_ptrs, qout_ptrs, kout_ptrs, cache_ptrs, cos_q, sin_q, cos_k, sin_k, bias_q, bias_k, ring_pos, qp, kp, qk_grid, stream);
            } else {
                if (pow2_chunks) launch_qk_fused<T, false, false, true>(q_ptrs, k_ptrs, qout_ptrs, kout_ptrs, cache_ptrs, cos_q, sin_q, cos_k, sin_k, bias_q, bias_k, ring_pos, qp, kp, qk_grid, stream);
                else launch_qk_fused<T, false, false, false>(q_ptrs, k_ptrs, qout_ptrs, kout_ptrs, cache_ptrs, cos_q, sin_q, cos_k, sin_k, bias_q, bias_k, ring_pos, qp, kp, qk_grid, stream);
            }
        }
        return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
    }

    const dim3 q_grid = make_grid(q_nx, q_bh, L);
    if (has_bq) {
        if (pow2_chunks) launch_q_only<T, true, true>(q_ptrs, qout_ptrs, cos_q, sin_q, bias_q, qp, q_grid, stream);
        else launch_q_only<T, true, false>(q_ptrs, qout_ptrs, cos_q, sin_q, bias_q, qp, q_grid, stream);
    } else {
        if (pow2_chunks) launch_q_only<T, false, true>(q_ptrs, qout_ptrs, cos_q, sin_q, bias_q, qp, q_grid, stream);
        else launch_q_only<T, false, false>(q_ptrs, qout_ptrs, cos_q, sin_q, bias_q, qp, q_grid, stream);
    }
    if (cudaGetLastError() != cudaSuccess) return 3;

    const dim3 k_grid = make_grid(k_nx, k_bh, L);
    if (has_bk) {
        if (has_kout) {
            if (pow2_chunks) launch_k_only<T, true, true, true>(k_ptrs, kout_ptrs, cache_ptrs, cos_k, sin_k, bias_k, ring_pos, kp, k_grid, stream);
            else launch_k_only<T, true, true, false>(k_ptrs, kout_ptrs, cache_ptrs, cos_k, sin_k, bias_k, ring_pos, kp, k_grid, stream);
        } else {
            if (pow2_chunks) launch_k_only<T, true, false, true>(k_ptrs, kout_ptrs, cache_ptrs, cos_k, sin_k, bias_k, ring_pos, kp, k_grid, stream);
            else launch_k_only<T, true, false, false>(k_ptrs, kout_ptrs, cache_ptrs, cos_k, sin_k, bias_k, ring_pos, kp, k_grid, stream);
        }
    } else {
        if (has_kout) {
            if (pow2_chunks) launch_k_only<T, false, true, true>(k_ptrs, kout_ptrs, cache_ptrs, cos_k, sin_k, bias_k, ring_pos, kp, k_grid, stream);
            else launch_k_only<T, false, true, false>(k_ptrs, kout_ptrs, cache_ptrs, cos_k, sin_k, bias_k, ring_pos, kp, k_grid, stream);
        } else {
            if (pow2_chunks) launch_k_only<T, false, false, true>(k_ptrs, kout_ptrs, cache_ptrs, cos_k, sin_k, bias_k, ring_pos, kp, k_grid, stream);
            else launch_k_only<T, false, false, false>(k_ptrs, kout_ptrs, cache_ptrs, cos_k, sin_k, bias_k, ring_pos, kp, k_grid, stream);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

} // namespace

extern "C" {

const char* branchrt_axial_rope_version(void) {
    return "branchrt-fused-axial-rope-kv 0.1.0 (" BRANCHRT_CUDA_TAG ", " BRANCHRT_TARGET_ARCH ")";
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
