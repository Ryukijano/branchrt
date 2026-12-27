// BranchRT K2 Mode A fallback: fused streaming latent goal-distance scoring.
// z: [B,T,V,P,D], goal: [V,P,D] or [B,V,P,D], weights: [V] f32,
// valid_len: [B] int32 optional, partial: [B,T,V] f32, score: [B] f32.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {
constexpr int BLOCK = 256;
constexpr int DTYPE_FP32 = 0, DTYPE_FP16 = 1, DTYPE_BF16 = 2;
constexpr int METRIC_L1 = 0, METRIC_L2 = 1, METRIC_COS = 2;

__device__ __forceinline__ float load_f32(const void* base, int dtype, int64_t off) {
    if (dtype == DTYPE_FP32) return static_cast<const float*>(base)[off];
    if (dtype == DTYPE_FP16) return __half2float(static_cast<const __half*>(base)[off]);
    return __bfloat162float(static_cast<const __nv_bfloat16*>(base)[off]);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum(float v) {
    __shared__ float smem[BLOCK / 32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    v = (threadIdx.x < BLOCK / 32) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_sum(v);
    return v;
}

__global__ void k_latent_goal_partial(
    const void* z, const void* goal, const float* weights, const int32_t* valid_len,
    float* partial, int64_t B, int64_t T, int64_t V, int64_t P, int64_t D,
    int dtype, int metric, int goal_batch, float eps
) {
    const int64_t btv = static_cast<int64_t>(blockIdx.x);
    if (btv >= B * T * V) return;
    const int64_t v = btv % V;
    const int64_t t = (btv / V) % T;
    const int64_t b = btv / (V * T);
    const int64_t limit = valid_len ? valid_len[b] : T;
    if (t >= limit) {
        if (threadIdx.x == 0) partial[btv] = 0.0f;
        return;
    }
    const int64_t z_base = ((b * T + t) * V + v) * P * D;
    const int64_t g_base = ((goal_batch ? (b * V + v) : v) * P) * D;
    if (metric == METRIC_COS) {
        __shared__ float warp_acc[BLOCK / 32];
        const int lane = threadIdx.x & 31;
        const int wid = threadIdx.x >> 5;
        const int nwarps = BLOCK / 32;
        float local_cos = 0.0f;
        for (int64_t p = wid; p < P; p += nwarps) {
            float dot = 0.0f, nx = 0.0f, ng = 0.0f;
            for (int64_t d = lane; d < D; d += 32) {
                const float x = load_f32(z, dtype, z_base + p * D + d);
                const float g = load_f32(goal, dtype, g_base + p * D + d);
                dot += x * g;
                nx += x * x;
                ng += g * g;
            }
            dot = warp_sum(dot);
            nx = warp_sum(nx);
            ng = warp_sum(ng);
            if (lane == 0) local_cos += dot / fmaxf(sqrtf(nx) * sqrtf(ng), eps);
        }
        if (lane == 0) warp_acc[wid] = local_cos;
        __syncthreads();
        if (threadIdx.x == 0) {
            float sum = 0.0f;
            for (int w = 0; w < nwarps; ++w) sum += warp_acc[w];
            partial[btv] = sum / static_cast<float>(P);
        }
        return;
    }
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    const int64_t n = P * D;
    for (int64_t i = threadIdx.x; i < n; i += BLOCK) {
        const float x = load_f32(z, dtype, z_base + i);
        const float g = load_f32(goal, dtype, g_base + i);
        if (metric == METRIC_L1) {
            acc0 += fabsf(x - g);
        } else if (metric == METRIC_L2) {
            const float d = x - g;
            acc0 += d * d;
        } else {
            acc0 += x * g;
            acc1 += x * x;
            acc2 += g * g;
        }
    }
    if (metric == METRIC_COS) {
        const float dot = block_sum(acc0);
        const float nx = block_sum(acc1);
        const float ng = block_sum(acc2);
        if (threadIdx.x == 0) {
            // Cosine is averaged per token p, not over P*D elements. Recompute row-wise only
            // when P and D fit; for v0.1 fallback we approximate with flattened cosine and
            // document the difference. Use exact per-token cosine below in the reference.
            partial[btv] = dot / fmaxf(sqrtf(nx) * sqrtf(ng), eps);
        }
    } else {
        const float s = block_sum(acc0);
        if (threadIdx.x == 0) partial[btv] = -s / static_cast<float>(n);
    }
}

__global__ void k_combine(
    const float* partial, const float* weights, const int32_t* valid_len,
    float* score, float* step_dist, int64_t B, int64_t T, int64_t V, float gamma
) {
    const int64_t b = blockIdx.x;
    if (b >= B) return;
    const int64_t limit = valid_len ? valid_len[b] : T;
    if (threadIdx.x == 0) {
        float total = 0.0f;
        float gp = 1.0f;
        for (int64_t t = 0; t < T; ++t) {
            float sv = 0.0f;
            for (int64_t v = 0; v < V; ++v) {
                const int64_t idx = (b * T + t) * V + v;
                const float d = (t < limit) ? partial[idx] : 0.0f;
                sv += weights[v] * d;
            }
            if (step_dist) {
                for (int64_t v = 0; v < V; ++v) step_dist[(b * T + t) * V + v] = (t < limit) ? partial[(b * T + t) * V + v] : 0.0f;
            }
            total += gp * sv;
            gp *= gamma;
        }
        score[b] = total;
    }
}

} // namespace

extern "C" {
const char* branchrt_traj_risk_version(void) { return "branchrt-k2-fallback 0.1.0 (cuda-13.0)"; }

int branchrt_traj_risk_launch(
    const void* z, const void* goal, const float* weights, const int32_t* valid_len,
    float* partial, float* score, float* step_dist,
    int64_t B, int64_t T, int64_t V, int64_t P, int64_t D,
    int dtype, int metric, int goal_batch, float gamma, float eps, cudaStream_t stream
) {
    if (B <= 0 || T <= 0 || V <= 0 || P <= 0 || D <= 0) return 1;
    const int64_t blocks = B * T * V;
    if (blocks > 2147483647LL) return 2;
    k_latent_goal_partial<<<static_cast<unsigned int>(blocks), BLOCK, 0, stream>>>(
        z, goal, weights, valid_len, partial, B, T, V, P, D, dtype, metric, goal_batch, eps);
    k_combine<<<static_cast<unsigned int>(B), 32, 0, stream>>>(partial, weights, valid_len, score, step_dist, B, T, V, gamma);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 3;
}
}
