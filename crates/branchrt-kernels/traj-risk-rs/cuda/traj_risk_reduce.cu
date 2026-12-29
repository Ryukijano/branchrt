// BranchRT K2 Mode A fallback: fused streaming latent goal-distance scoring.
// z: [B,T,V,P,D], goal: [V,P,D] or [B,V,P,D], weights: [V] f32,
// valid_len: [B] int32 optional, partial: [B,T,V] f32, score: [B] f32.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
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

constexpr int BLOCK = 256;
constexpr int DTYPE_FP32 = 0;
constexpr int DTYPE_FP16 = 1;
// Reserved tag for callers; bf16 is the implicit else-branch in dispatch.
[[maybe_unused]] constexpr int DTYPE_BF16 = 2;
constexpr int METRIC_L1 = 0;
constexpr int METRIC_L2 = 1;
constexpr int METRIC_COS = 2;

static_assert(sizeof(__half2) == 4 && sizeof(__nv_bfloat162) == 4, "vec2 types must be 4 bytes");

__host__ __device__ __forceinline__ bool is_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & static_cast<uintptr_t>(15u)) == 0u;
}

struct FastDiv32 {
    uint32_t div;
    uint32_t mul;
    uint32_t shr;
};

inline FastDiv32 make_fastdiv32(uint32_t d) {
    FastDiv32 fd{d, 0u, 0u};
    if (d == 0u) return fd;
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

template <typename ScalarT>
__device__ __forceinline__ float to_f32(ScalarT v);

template <>
__device__ __forceinline__ float to_f32<float>(float v) { return v; }

template <>
__device__ __forceinline__ float to_f32<__half>(__half v) { return __half2float(v); }

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename ScalarT>
struct VecTraits;

template <>
struct VecTraits<float> {
    static constexpr int VEC = 4;

    __device__ __forceinline__ static void load(const float* ptr, float (&out)[4]) {
        const float4 v = *static_cast<const float4*>(static_cast<const void*>(ptr));
        out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
    }

    __device__ __forceinline__ static void load_ldg(const float* ptr, float (&out)[4]) {
        const float4 v = __ldg(static_cast<const float4*>(static_cast<const void*>(ptr)));
        out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
    }
};

template <>
struct VecTraits<__half> {
    static constexpr int VEC = 8;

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
};

template <>
struct VecTraits<__nv_bfloat16> {
    static constexpr int VEC = 8;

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
};

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum(float v) {
    __shared__ float smem[BLOCK / 32];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    v = (static_cast<int>(threadIdx.x) < BLOCK / 32) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_sum(v);
    return v;
}

template <typename ScalarT, int Metric, bool Vec>
__global__ void k_latent_goal_partial(
    const void* z, const void* goal, const int32_t* valid_len,
    float* partial, int64_t B, int64_t T, int64_t V, int64_t P, int64_t D,
    FastDiv32 fd_V, FastDiv32 fd_T, int goal_batch, float eps
) {
    const int64_t btv = static_cast<int64_t>(blockIdx.x);
    if (btv >= B * T * V) return;

    const uint32_t btv32 = static_cast<uint32_t>(btv);
    const uint32_t bt32 = fastdiv_u32(btv32, fd_V);
    const uint32_t v32 = btv32 - bt32 * fd_V.div;
    const uint32_t b32 = fastdiv_u32(bt32, fd_T);
    const uint32_t t32 = bt32 - b32 * fd_T.div;

    const int64_t b = static_cast<int64_t>(b32);
    const int64_t t = static_cast<int64_t>(t32);
    const int64_t v = static_cast<int64_t>(v32);

    const int64_t limit = valid_len ? static_cast<int64_t>(__ldg(valid_len + b)) : T;
    if (t >= limit) {
        if (threadIdx.x == 0) partial[btv] = 0.0f;
        return;
    }

    const int64_t z_base = btv * P * D;
    const int64_t g_base = ((goal_batch ? (b * V + v) : v) * P) * D;
    const ScalarT* z_ptr = static_cast<const ScalarT*>(z) + z_base;
    const ScalarT* g_ptr = static_cast<const ScalarT*>(goal) + g_base;

    if constexpr (Metric == METRIC_COS) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int wid = static_cast<int>(threadIdx.x) >> 5;
        constexpr int nwarps = BLOCK / 32;
        float local_cos = 0.0f;
        for (int64_t p = wid; p < P; p += nwarps) {
            const ScalarT* zp = z_ptr + p * D;
            const ScalarT* gp = g_ptr + p * D;
            float dot = 0.0f, nx = 0.0f, ng = 0.0f;
            if constexpr (Vec) {
                constexpr int VEC = VecTraits<ScalarT>::VEC;
                const int64_t d_vec = D / VEC;
                float dot1 = 0.0f, nx1 = 0.0f, ng1 = 0.0f;
                for (int64_t dv = lane; dv < d_vec; dv += 32) {
                    float xv[VEC], gv[VEC];
                    VecTraits<ScalarT>::load(zp + dv * VEC, xv);
                    VecTraits<ScalarT>::load_ldg(gp + dv * VEC, gv);
                    #pragma unroll
                    for (int k = 0; k < VEC; k += 2) {
                        const float x0 = xv[k];
                        const float g0 = gv[k];
                        dot += x0 * g0;
                        nx  += x0 * x0;
                        ng  += g0 * g0;
                        const float x1 = xv[k + 1];
                        const float g1 = gv[k + 1];
                        dot1 += x1 * g1;
                        nx1  += x1 * x1;
                        ng1  += g1 * g1;
                    }
                }
                dot += dot1;
                nx  += nx1;
                ng  += ng1;
            } else {
                for (int64_t d = lane; d < D; d += 32) {
                    const float x = to_f32(zp[d]);
                    const float g = to_f32(__ldg(gp + d));
                    dot += x * g;
                    nx  += x * x;
                    ng  += g * g;
                }
            }
            dot = warp_sum(dot);
            nx  = warp_sum(nx);
            ng  = warp_sum(ng);
            if (lane == 0) local_cos += dot / fmaxf(sqrtf(nx) * sqrtf(ng), eps);
        }
        const float sum = block_sum((lane == 0) ? local_cos : 0.0f);
        if (threadIdx.x == 0) partial[btv] = sum / static_cast<float>(P);
    } else {
        float acc0 = 0.0f;
        const int64_t n = P * D;
        if constexpr (Vec) {
            constexpr int VEC = VecTraits<ScalarT>::VEC;
            const int64_t n_vec = n / VEC;
            float acc1 = 0.0f;
            for (int64_t i = static_cast<int64_t>(threadIdx.x); i < n_vec; i += BLOCK) {
                float xv[VEC], gv[VEC];
                VecTraits<ScalarT>::load(z_ptr + i * VEC, xv);
                VecTraits<ScalarT>::load_ldg(g_ptr + i * VEC, gv);
                #pragma unroll
                for (int k = 0; k < VEC; k += 2) {
                    if constexpr (Metric == METRIC_L1) {
                        acc0 += fabsf(xv[k] - gv[k]);
                        acc1 += fabsf(xv[k + 1] - gv[k + 1]);
                    } else {
                        const float diff0 = xv[k] - gv[k];
                        const float diff1 = xv[k + 1] - gv[k + 1];
                        acc0 += diff0 * diff0;
                        acc1 += diff1 * diff1;
                    }
                }
            }
            acc0 += acc1;
        } else {
            for (int64_t i = static_cast<int64_t>(threadIdx.x); i < n; i += BLOCK) {
                const float x = to_f32(z_ptr[i]);
                const float g = to_f32(__ldg(g_ptr + i));
                if constexpr (Metric == METRIC_L1) {
                    acc0 += fabsf(x - g);
                } else {
                    const float diff = x - g;
                    acc0 += diff * diff;
                }
            }
        }
        const float s = block_sum(acc0);
        if (threadIdx.x == 0) partial[btv] = -s / static_cast<float>(n);
    }
}

__global__ void k_combine(
    const float* partial, const float* weights, const int32_t* valid_len,
    float* score, float* step_dist, int64_t B, int64_t T, int64_t V, float gamma
) {
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    if (b >= B) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t limit = valid_len ? static_cast<int64_t>(__ldg(valid_len + b)) : T;

    float total = 0.0f;
    float gp = 1.0f;

    if (V <= 32) {
        const bool active = static_cast<int64_t>(tid) < V;
        const float w_v = active ? __ldg(weights + tid) : 0.0f;
        for (int64_t t = 0; t < T; ++t) {
            const int64_t row_off = (b * T + t) * V;
            float d = 0.0f;
            if (active) {
                if (t < limit) d = partial[row_off + tid];
                if (step_dist) step_dist[row_off + tid] = d;
            }
            const float sv = warp_sum(w_v * d);
            if (tid == 0) {
                total += gp * sv;
                gp *= gamma;
            }
        }
    } else {
        for (int64_t t = 0; t < T; ++t) {
            const int64_t row_off = (b * T + t) * V;
            const bool valid_t = (t < limit);
            float sv_part = 0.0f;
            for (int64_t v = tid; v < V; v += 32) {
                const float d = valid_t ? partial[row_off + v] : 0.0f;
                if (step_dist) step_dist[row_off + v] = d;
                sv_part += __ldg(weights + v) * d;
            }
            const float sv = warp_sum(sv_part);
            if (tid == 0) {
                total += gp * sv;
                gp *= gamma;
            }
        }
    }
    if (tid == 0) score[b] = total;
}

template <typename ScalarT, int Metric>
void launch_partial_metric(
    const void* z, const void* goal, const int32_t* valid_len,
    float* partial, int64_t B, int64_t T, int64_t V, int64_t P, int64_t D,
    FastDiv32 fd_V, FastDiv32 fd_T, int goal_batch, float eps,
    unsigned int blocks, cudaStream_t stream
) {
    constexpr int VEC = VecTraits<ScalarT>::VEC;
    const bool aligned = is_aligned16(z) && is_aligned16(goal);
    bool use_vec = false;
    if constexpr (Metric == METRIC_COS) {
        use_vec = aligned && ((D % VEC) == 0);
    } else {
        const int64_t pd_mod = ((P % VEC) * (D % VEC)) % VEC;
        use_vec = aligned && (pd_mod == 0);
    }
    if (use_vec) {
        k_latent_goal_partial<ScalarT, Metric, true><<<blocks, BLOCK, 0, stream>>>(
            z, goal, valid_len, partial, B, T, V, P, D, fd_V, fd_T, goal_batch, eps);
    } else {
        k_latent_goal_partial<ScalarT, Metric, false><<<blocks, BLOCK, 0, stream>>>(
            z, goal, valid_len, partial, B, T, V, P, D, fd_V, fd_T, goal_batch, eps);
    }
}

template <typename ScalarT>
void launch_partial_dtype(
    const void* z, const void* goal, const int32_t* valid_len,
    float* partial, int64_t B, int64_t T, int64_t V, int64_t P, int64_t D,
    FastDiv32 fd_V, FastDiv32 fd_T, int metric, int goal_batch, float eps,
    unsigned int blocks, cudaStream_t stream
) {
    if (metric == METRIC_L1) {
        launch_partial_metric<ScalarT, METRIC_L1>(
            z, goal, valid_len, partial, B, T, V, P, D, fd_V, fd_T, goal_batch, eps, blocks, stream);
    } else if (metric == METRIC_COS) {
        launch_partial_metric<ScalarT, METRIC_COS>(
            z, goal, valid_len, partial, B, T, V, P, D, fd_V, fd_T, goal_batch, eps, blocks, stream);
    } else {
        launch_partial_metric<ScalarT, METRIC_L2>(
            z, goal, valid_len, partial, B, T, V, P, D, fd_V, fd_T, goal_batch, eps, blocks, stream);
    }
}

} // namespace

extern "C" {

const char* branchrt_traj_risk_version(void) {
    return "branchrt-k2-fallback 0.1.0 (" BRANCHRT_CUDA_TAG ")";
}

int branchrt_traj_risk_launch(
    const void* z, const void* goal, const float* weights, const int32_t* valid_len,
    float* partial, float* score, float* step_dist,
    int64_t B, int64_t T, int64_t V, int64_t P, int64_t D,
    int dtype, int metric, int goal_batch, float gamma, float eps, cudaStream_t stream
) {
    if (B <= 0 || T <= 0 || V <= 0 || P <= 0 || D <= 0) return 1;
    const int64_t blocks = B * T * V;
    if (blocks > 2147483647LL) return 2;

    const FastDiv32 fd_V = make_fastdiv32(static_cast<uint32_t>(V));
    const FastDiv32 fd_T = make_fastdiv32(static_cast<uint32_t>(T));
    const unsigned int block_cnt = static_cast<unsigned int>(blocks);

    if (dtype == DTYPE_FP32) {
        launch_partial_dtype<float>(
            z, goal, valid_len, partial, B, T, V, P, D, fd_V, fd_T, metric, goal_batch, eps, block_cnt, stream);
    } else if (dtype == DTYPE_FP16) {
        launch_partial_dtype<__half>(
            z, goal, valid_len, partial, B, T, V, P, D, fd_V, fd_T, metric, goal_batch, eps, block_cnt, stream);
    } else {
        launch_partial_dtype<__nv_bfloat16>(
            z, goal, valid_len, partial, B, T, V, P, D, fd_V, fd_T, metric, goal_batch, eps, block_cnt, stream);
    }
    if (cudaGetLastError() != cudaSuccess) return 3;

    k_combine<<<static_cast<unsigned int>(B), 32, 0, stream>>>(
        partial, weights, valid_len, score, step_dist, B, T, V, gamma);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}

} // extern "C"
