#include "branchrt_cuda_shim.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <string.h>

static int32_t ensure_primary_ctx(int32_t device_id) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) {
        return (int32_t)err;
    }
    /* Force lazy runtime context initialization so Driver cuMem* APIs see an active context. */
    err = cudaFree(NULL);
    return (int32_t)err;
}

int32_t brt_cuda_driver_init(void) {
    return (int32_t)cuInit(0);
}

int32_t brt_cuda_get_device_count(int32_t *out_count) {
    if (out_count == NULL) {
        return (int32_t)cudaErrorInvalidValue;
    }
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err == cudaSuccess) {
        *out_count = (int32_t)count;
    }
    return (int32_t)err;
}

int32_t brt_cuda_query_device(int32_t device_id, BrtDeviceProps *out_props) {
    if (out_props == NULL) {
        return (int32_t)cudaErrorInvalidValue;
    }
    memset(out_props, 0, sizeof(*out_props));
    out_props->device_id = device_id;

    int32_t err = ensure_primary_ctx(device_id);
    if (err != 0) {
        return err;
    }

    int val = 0;
    cudaError_t r;

    r = cudaDeviceGetAttribute(&val, cudaDevAttrIntegrated, device_id);
    if (r != cudaSuccess) return (int32_t)r;
    out_props->integrated = (int32_t)val;

    r = cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, device_id);
    if (r != cudaSuccess) return (int32_t)r;
    out_props->sm_count = (int32_t)val;

    r = cudaDeviceGetAttribute(&val, cudaDevAttrComputeCapabilityMajor, device_id);
    if (r != cudaSuccess) return (int32_t)r;
    out_props->cc_major = (int32_t)val;

    r = cudaDeviceGetAttribute(&val, cudaDevAttrComputeCapabilityMinor, device_id);
    if (r != cudaSuccess) return (int32_t)r;
    out_props->cc_minor = (int32_t)val;

    r = cudaDeviceGetAttribute(&val, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device_id);
    if (r != cudaSuccess) return (int32_t)r;
    out_props->max_smem_per_sm = (int32_t)val;

    r = cudaDeviceGetAttribute(&val, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_id);
    if (r != cudaSuccess) return (int32_t)r;
    out_props->max_smem_per_block_optin = (int32_t)val;

    r = cudaDeviceGetAttribute(&val, cudaDevAttrManagedMemory, device_id);
    if (r != cudaSuccess) return (int32_t)r;
    out_props->managed_memory = (int32_t)val;

    r = cudaDeviceGetAttribute(&val, cudaDevAttrConcurrentManagedAccess, device_id);
    if (r != cudaSuccess) return (int32_t)r;
    out_props->concurrent_managed_access = (int32_t)val;

    r = cudaDeviceGetAttribute(&val, cudaDevAttrPageableMemoryAccess, device_id);
    if (r != cudaSuccess) return (int32_t)r;
    out_props->pageable_memory_access = (int32_t)val;

    r = cudaDeviceGetAttribute(&val, cudaDevAttrPageableMemoryAccessUsesHostPageTables, device_id);
    if (r != cudaSuccess) return (int32_t)r;
    out_props->pageable_uses_host_page_tables = (int32_t)val;

    struct cudaDeviceProp prop;
    memset(&prop, 0, sizeof(prop));
    r = cudaGetDeviceProperties(&prop, device_id);
    if (r != cudaSuccess) return (int32_t)r;
    out_props->total_global_mem = (uint64_t)prop.totalGlobalMem;
    out_props->l2_cache_bytes = (uint64_t)prop.l2CacheSize;
    strncpy(out_props->name, prop.name, sizeof(out_props->name) - 1);
    out_props->name[sizeof(out_props->name) - 1] = '\0';

    CUdevice cudev = 0;
    CUresult cr = cuDeviceGet(&cudev, device_id);
    if (cr == CUDA_SUCCESS) {
        int vmm = 0;
        if (cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cudev) == CUDA_SUCCESS) {
            out_props->vmm_supported = (int32_t)vmm;
        }
    }
    return 0;
}

int32_t brt_cuda_mem_get_info(int32_t device_id, size_t *out_free, size_t *out_total) {
    if (out_free == NULL || out_total == NULL) {
        return (int32_t)cudaErrorInvalidValue;
    }
    int32_t err = ensure_primary_ctx(device_id);
    if (err != 0) return err;
    return (int32_t)cudaMemGetInfo(out_free, out_total);
}

const char *brt_cuda_runtime_error_string(int32_t err) {
    const char *s = cudaGetErrorString((cudaError_t)err);
    return s != NULL ? s : "unknown cuda runtime error";
}

const char *brt_cuda_driver_error_string(int32_t err) {
    const char *s = NULL;
    if (cuGetErrorString((CUresult)err, &s) == CUDA_SUCCESS && s != NULL) {
        return s;
    }
    return "unknown cuda driver error";
}

int32_t brt_cuda_set_device(int32_t device_id) {
    return (int32_t)cudaSetDevice(device_id);
}

int32_t brt_cuda_stream_create_non_blocking(int32_t device_id, void **out_stream) {
    if (out_stream == NULL) return (int32_t)cudaErrorInvalidValue;
    cudaError_t r = cudaSetDevice(device_id);
    if (r != cudaSuccess) return (int32_t)r;
    cudaStream_t s = NULL;
    r = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (r == cudaSuccess) {
        *out_stream = (void *)s;
    }
    return (int32_t)r;
}

int32_t brt_cuda_stream_destroy(int32_t device_id, void *stream) {
    cudaError_t r = cudaSetDevice(device_id);
    if (r != cudaSuccess) return (int32_t)r;
    return (int32_t)cudaStreamDestroy((cudaStream_t)stream);
}

int32_t brt_cuda_stream_synchronize(int32_t device_id, void *stream) {
    cudaError_t r = cudaSetDevice(device_id);
    if (r != cudaSuccess) return (int32_t)r;
    return (int32_t)cudaStreamSynchronize((cudaStream_t)stream);
}

int32_t brt_cuda_stream_wait_event(int32_t device_id, void *stream, void *event) {
    cudaError_t r = cudaSetDevice(device_id);
    if (r != cudaSuccess) return (int32_t)r;
    return (int32_t)cudaStreamWaitEvent((cudaStream_t)stream, (cudaEvent_t)event, 0);
}

int32_t brt_cuda_event_create(int32_t device_id, int32_t disable_timing, void **out_event) {
    if (out_event == NULL) return (int32_t)cudaErrorInvalidValue;
    cudaError_t r = cudaSetDevice(device_id);
    if (r != cudaSuccess) return (int32_t)r;
    unsigned int flags = disable_timing ? cudaEventDisableTiming : cudaEventDefault;
    cudaEvent_t ev = NULL;
    r = cudaEventCreateWithFlags(&ev, flags);
    if (r == cudaSuccess) {
        *out_event = (void *)ev;
    }
    return (int32_t)r;
}

int32_t brt_cuda_event_destroy(int32_t device_id, void *event) {
    cudaError_t r = cudaSetDevice(device_id);
    if (r != cudaSuccess) return (int32_t)r;
    return (int32_t)cudaEventDestroy((cudaEvent_t)event);
}

int32_t brt_cuda_event_record(int32_t device_id, void *event, void *stream) {
    cudaError_t r = cudaSetDevice(device_id);
    if (r != cudaSuccess) return (int32_t)r;
    return (int32_t)cudaEventRecord((cudaEvent_t)event, (cudaStream_t)stream);
}

int32_t brt_cuda_event_query(int32_t device_id, void *event, int32_t *out_cuda_err) {
    cudaError_t r = cudaSetDevice(device_id);
    if (r != cudaSuccess) {
        if (out_cuda_err != NULL) *out_cuda_err = (int32_t)r;
        return -1;
    }
    r = cudaEventQuery((cudaEvent_t)event);
    if (out_cuda_err != NULL) *out_cuda_err = (int32_t)r;
    if (r == cudaSuccess) return 0;
    if (r == cudaErrorNotReady) return 1;
    return -1;
}

int32_t brt_cuda_event_synchronize(int32_t device_id, void *event) {
    cudaError_t r = cudaSetDevice(device_id);
    if (r != cudaSuccess) return (int32_t)r;
    return (int32_t)cudaEventSynchronize((cudaEvent_t)event);
}

int32_t brt_cuda_event_elapsed_ms(float *out_ms, void *start_ev, void *end_ev) {
    if (out_ms == NULL) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)cudaEventElapsedTime(out_ms, (cudaEvent_t)start_ev, (cudaEvent_t)end_ev);
}

int32_t brt_cuda_malloc_managed(int32_t device_id, size_t bytes, void **out_ptr) {
    if (out_ptr == NULL) return (int32_t)cudaErrorInvalidValue;
    cudaError_t r = cudaSetDevice(device_id);
    if (r != cudaSuccess) return (int32_t)r;
    void *ptr = NULL;
    r = cudaMallocManaged(&ptr, bytes, cudaMemAttachGlobal);
    if (r == cudaSuccess) {
        *out_ptr = ptr;
    }
    return (int32_t)r;
}

int32_t brt_cuda_free(int32_t device_id, void *ptr) {
    if (ptr == NULL) return 0;
    cudaError_t r = cudaSetDevice(device_id);
    if (r != cudaSuccess) return (int32_t)r;
    return (int32_t)cudaFree(ptr);
}

int32_t brt_cuda_mem_advise_read_mostly(
    int32_t device_id,
    const void *ptr,
    size_t bytes,
    int32_t enable) {
    if (ptr == NULL || bytes == 0) return (int32_t)cudaErrorInvalidValue;
    cudaError_t r = cudaSetDevice(device_id);
    if (r != cudaSuccess) return (int32_t)r;
    enum cudaMemoryAdvise advice =
        enable ? cudaMemAdviseSetReadMostly : cudaMemAdviseUnsetReadMostly;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
    struct cudaMemLocation loc;
    loc.type = cudaMemLocationTypeDevice;
    loc.id = device_id;
    return (int32_t)cudaMemAdvise(ptr, bytes, advice, loc);
#else
    return (int32_t)cudaMemAdvise(ptr, bytes, advice, device_id);
#endif
}

int32_t brt_cuda_mem_prefetch_async(
    int32_t device_id,
    const void *ptr,
    size_t bytes,
    void *stream) {
    if (ptr == NULL || bytes == 0) return (int32_t)cudaErrorInvalidValue;
    cudaError_t r = cudaSetDevice(device_id);
    if (r != cudaSuccess) return (int32_t)r;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
    struct cudaMemLocation loc;
    loc.type = cudaMemLocationTypeDevice;
    loc.id = device_id;
    return (int32_t)cudaMemPrefetchAsync(ptr, bytes, loc, 0u, (cudaStream_t)stream);
#else
    return (int32_t)cudaMemPrefetchAsync(ptr, bytes, device_id, (cudaStream_t)stream);
#endif
}

int32_t brt_cuda_malloc_device(int32_t device_id, size_t bytes, void **out_ptr) {
    if (out_ptr == NULL) return (int32_t)cudaErrorInvalidValue;
    cudaError_t r = cudaSetDevice(device_id);
    if (r != cudaSuccess) return (int32_t)r;
    void *ptr = NULL;
    r = cudaMalloc(&ptr, bytes);
    if (r == cudaSuccess) {
        *out_ptr = ptr;
    }
    return (int32_t)r;
}

int32_t brt_cuda_host_alloc(int32_t device_id, size_t bytes, void **out_ptr) {
    if (out_ptr == NULL) return (int32_t)cudaErrorInvalidValue;
    cudaError_t r = cudaSetDevice(device_id);
    if (r != cudaSuccess) return (int32_t)r;
    void *ptr = NULL;
    r = cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault);
    if (r == cudaSuccess) {
        *out_ptr = ptr;
    }
    return (int32_t)r;
}

int32_t brt_cuda_free_host(int32_t device_id, void *ptr) {
    if (ptr == NULL) return 0;
    cudaError_t r = cudaSetDevice(device_id);
    if (r != cudaSuccess) return (int32_t)r;
    return (int32_t)cudaFreeHost(ptr);
}

int32_t brt_cuda_memset_async(
    int32_t device_id,
    void *ptr,
    int32_t value,
    size_t bytes,
    void *stream) {
    cudaError_t r = cudaSetDevice(device_id);
    if (r != cudaSuccess) return (int32_t)r;
    return (int32_t)cudaMemsetAsync(ptr, value, bytes, (cudaStream_t)stream);
}

int32_t brt_cuda_memcpy_async(
    int32_t device_id,
    void *dst,
    const void *src,
    size_t bytes,
    int32_t kind,
    void *stream) {
    cudaError_t r = cudaSetDevice(device_id);
    if (r != cudaSuccess) return (int32_t)r;
    enum cudaMemcpyKind k = cudaMemcpyDefault;
    switch (kind) {
        case 0: k = cudaMemcpyHostToHost; break;
        case 1: k = cudaMemcpyHostToDevice; break;
        case 2: k = cudaMemcpyDeviceToHost; break;
        case 3: k = cudaMemcpyDeviceToDevice; break;
        default: return (int32_t)cudaErrorInvalidValue;
    }
    return (int32_t)cudaMemcpyAsync(dst, src, bytes, k, (cudaStream_t)stream);
}

int32_t brt_cu_mem_get_granularity(int32_t device_id, size_t *out_granularity) {
    if (out_granularity == NULL) return (int32_t)CUDA_ERROR_INVALID_VALUE;
    int32_t ce = ensure_primary_ctx(device_id);
    if (ce != 0) return (int32_t)CUDA_ERROR_NOT_INITIALIZED;
    CUmemAllocationProp prop;
    memset(&prop, 0, sizeof(prop));
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
    size_t gran = 0;
    CUresult cr = cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (cr == CUDA_SUCCESS) {
        *out_granularity = gran;
    }
    return (int32_t)cr;
}

int32_t brt_cu_mem_address_reserve(uint64_t *out_va, size_t size, size_t alignment) {
    if (out_va == NULL) return (int32_t)CUDA_ERROR_INVALID_VALUE;
    CUdeviceptr va = 0;
    CUresult cr = cuMemAddressReserve(&va, size, alignment, 0, 0);
    if (cr == CUDA_SUCCESS) {
        *out_va = (uint64_t)va;
    }
    return (int32_t)cr;
}

int32_t brt_cu_mem_address_free(uint64_t va, size_t size) {
    if (va == 0 || size == 0) return (int32_t)CUDA_SUCCESS;
    return (int32_t)cuMemAddressFree((CUdeviceptr)va, size);
}

int32_t brt_cu_mem_create(int32_t device_id, size_t size, uint64_t *out_handle) {
    if (out_handle == NULL) return (int32_t)CUDA_ERROR_INVALID_VALUE;
    int32_t ce = ensure_primary_ctx(device_id);
    if (ce != 0) return (int32_t)CUDA_ERROR_NOT_INITIALIZED;
    CUmemAllocationProp prop;
    memset(&prop, 0, sizeof(prop));
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
    CUmemGenericAllocationHandle handle = 0;
    CUresult cr = cuMemCreate(&handle, size, &prop, 0);
    if (cr == CUDA_SUCCESS) {
        *out_handle = (uint64_t)handle;
    }
    return (int32_t)cr;
}

int32_t brt_cu_mem_map(uint64_t va, size_t size, uint64_t handle) {
    return (int32_t)cuMemMap((CUdeviceptr)va, size, 0, (CUmemGenericAllocationHandle)handle, 0);
}

int32_t brt_cu_mem_set_access_rw(int32_t device_id, uint64_t va, size_t size) {
    CUmemAccessDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    desc.location.id = device_id;
    desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return (int32_t)cuMemSetAccess((CUdeviceptr)va, size, &desc, 1);
}

int32_t brt_cu_mem_unmap(uint64_t va, size_t size) {
    if (va == 0 || size == 0) return (int32_t)CUDA_SUCCESS;
    return (int32_t)cuMemUnmap((CUdeviceptr)va, size);
}

int32_t brt_cu_mem_release(uint64_t handle) {
    if (handle == 0) return (int32_t)CUDA_SUCCESS;
    return (int32_t)cuMemRelease((CUmemGenericAllocationHandle)handle);
}
