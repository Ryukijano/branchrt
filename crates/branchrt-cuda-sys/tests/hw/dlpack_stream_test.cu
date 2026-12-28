// CUDA sm_121a helper library for DLPack 1.x stream-ordered handoff tests.
// Verified directly against PyTorch 2.11's ATen/dlpack.h via static_assert.

#include <ATen/dlpack.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>

// Compile-time ABI verification against upstream PyTorch ATen/dlpack.h.
static_assert(DLPACK_MAJOR_VERSION == 1, "expected DLPack major 1");
static_assert(DLPACK_FLAG_BITMASK_READ_ONLY == 1UL, "expected READ_ONLY == 1");
static_assert(DLPACK_FLAG_BITMASK_IS_COPIED == 2UL, "expected IS_COPIED == 2");
static_assert(DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED == 4UL, "expected IS_SUBBYTE_TYPE_PADDED == 4");
static_assert(sizeof(DLPackVersion) == 8, "DLPackVersion size mismatch");
static_assert(sizeof(DLDevice) == 8, "DLDevice size mismatch");
static_assert(sizeof(DLDataType) == 4, "DLDataType size mismatch");
static_assert(sizeof(DLTensor) == 48, "DLTensor size mismatch");
static_assert(sizeof(DLManagedTensorVersioned) == 80, "DLManagedTensorVersioned size mismatch");
static_assert(offsetof(DLManagedTensorVersioned, version) == 0, "offset version");
static_assert(offsetof(DLManagedTensorVersioned, manager_ctx) == 8, "offset manager_ctx");
static_assert(offsetof(DLManagedTensorVersioned, deleter) == 16, "offset deleter");
static_assert(offsetof(DLManagedTensorVersioned, flags) == 24, "offset flags");
static_assert(offsetof(DLManagedTensorVersioned, dl_tensor) == 32, "offset dl_tensor");
static_assert(offsetof(DLTensor, data) == 0, "offset data");
static_assert(offsetof(DLTensor, device) == 8, "offset device");
static_assert(offsetof(DLTensor, ndim) == 16, "offset ndim");
static_assert(offsetof(DLTensor, dtype) == 20, "offset dtype");
static_assert(offsetof(DLTensor, shape) == 24, "offset shape");
static_assert(offsetof(DLTensor, strides) == 32, "offset strides");
static_assert(offsetof(DLTensor, byte_offset) == 40, "offset byte_offset");

__global__ void delayed_write_kernel_f32(
    float *dst,
    int64_t n,
    unsigned long long spin_cycles,
    float base) {
    // Only thread 0 in block 0 spins briefly so the stream genuinely remains pending
    // on the host while the DLPack capsule is released and deleter executes.
    if (blockIdx.x == 0 && threadIdx.x == 0 && spin_cycles > 0) {
        unsigned long long start = clock64();
        while ((clock64() - start) < spin_cycles) {
            // intentional bounded busy wait
        }
    }
    __syncthreads();
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        dst[i] = base + static_cast<float>(i % 1024) * 0.5f;
    }
}

__global__ void verify_f32_kernel(
    const float *src,
    int64_t n,
    float base,
    int32_t *out_bad_count) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    int32_t local_bad = 0;
    for (int64_t i = idx; i < n; i += stride) {
        float expected = base + static_cast<float>(i % 1024) * 0.5f;
        if (src[i] != expected) {
            local_bad += 1;
        }
    }
    if (local_bad > 0) {
        atomicAdd(out_bad_count, local_bad);
    }
}

extern "C" {

int32_t brt_test_abi_info(int32_t *out_sizes, int32_t *out_offsets) {
    if (!out_sizes || !out_offsets) return -1;
    out_sizes[0] = (int32_t)sizeof(DLPackVersion);
    out_sizes[1] = (int32_t)sizeof(DLDevice);
    out_sizes[2] = (int32_t)sizeof(DLDataType);
    out_sizes[3] = (int32_t)sizeof(DLTensor);
    out_sizes[4] = (int32_t)sizeof(DLManagedTensorVersioned);
    out_sizes[5] = (int32_t)DLPACK_FLAG_BITMASK_READ_ONLY;
    out_sizes[6] = (int32_t)DLPACK_FLAG_BITMASK_IS_COPIED;
    out_sizes[7] = (int32_t)DLPACK_MINOR_VERSION;

    out_offsets[0] = (int32_t)offsetof(DLManagedTensorVersioned, version);
    out_offsets[1] = (int32_t)offsetof(DLManagedTensorVersioned, manager_ctx);
    out_offsets[2] = (int32_t)offsetof(DLManagedTensorVersioned, deleter);
    out_offsets[3] = (int32_t)offsetof(DLManagedTensorVersioned, flags);
    out_offsets[4] = (int32_t)offsetof(DLManagedTensorVersioned, dl_tensor);
    return 0;
}

int32_t brt_test_launch_delayed_write_f32(
    void *dst_ptr,
    int64_t n,
    uint64_t spin_cycles,
    float base,
    void *stream_ptr) {
    if (!dst_ptr || n <= 0) return -1;
    int threads = 256;
    int blocks = 1; // Single block so __syncthreads() covers all writers after thread 0's delay.
    delayed_write_kernel_f32<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        reinterpret_cast<float *>(dst_ptr), n, static_cast<unsigned long long>(spin_cycles), base);
    return (int32_t)cudaGetLastError();
}

int32_t brt_test_verify_f32(
    const void *src_ptr,
    int64_t n,
    float base,
    void *stream_ptr,
    int32_t *out_bad_count) {
    if (!src_ptr || !out_bad_count || n <= 0) return -1;
    int32_t *d_bad = nullptr;
    cudaError_t err = cudaMalloc(&d_bad, sizeof(int32_t));
    if (err != cudaSuccess) return (int32_t)err;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    err = cudaMemsetAsync(d_bad, 0, sizeof(int32_t), s);
    if (err != cudaSuccess) {
        cudaFree(d_bad);
        return (int32_t)err;
    }
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    if (blocks > 128) blocks = 128;
    verify_f32_kernel<<<blocks, threads, 0, s>>>(
        reinterpret_cast<const float *>(src_ptr), n, base, d_bad);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFree(d_bad);
        return (int32_t)err;
    }
    int32_t h_bad = -1;
    err = cudaMemcpyAsync(&h_bad, d_bad, sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    if (err != cudaSuccess) {
        cudaFree(d_bad);
        return (int32_t)err;
    }
    err = cudaStreamSynchronize(s);
    cudaFree(d_bad);
    if (err != cudaSuccess) return (int32_t)err;
    *out_bad_count = h_bad;
    return 0;
}

int32_t brt_test_dlpack_consume_and_delete(
    DLManagedTensorVersioned *managed,
    uint64_t spin_cycles,
    float base,
    void *stream_ptr,
    void *out_event_ptr) {
    if (!managed) return -1;
    if (managed->version.major != DLPACK_MAJOR_VERSION) {
        if (managed->deleter) managed->deleter(managed);
        return -2;
    }
    int64_t n = 1;
    for (int i = 0; i < managed->dl_tensor.ndim; ++i) {
        n *= managed->dl_tensor.shape[i];
    }
    void *data = reinterpret_cast<uint8_t *>(managed->dl_tensor.data) + managed->dl_tensor.byte_offset;
    int32_t rc = brt_test_launch_delayed_write_f32(data, n, spin_cycles, base, stream_ptr);
    if (rc != 0) {
        if (managed->deleter) managed->deleter(managed);
        return rc;
    }
    if (out_event_ptr) {
        cudaError_t er = cudaEventRecord(
            reinterpret_cast<cudaEvent_t>(out_event_ptr),
            reinterpret_cast<cudaStream_t>(stream_ptr));
        if (er != cudaSuccess) {
            if (managed->deleter) managed->deleter(managed);
            return (int32_t)er;
        }
    }
    if (managed->deleter) {
        managed->deleter(managed);
    }
    return 0;
}

} // extern "C"
