#ifndef BRANCHRT_CUDA_SHIM_H
#define BRANCHRT_CUDA_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BrtDeviceProps {
    int32_t device_id;
    int32_t integrated;
    int32_t sm_count;
    int32_t cc_major;
    int32_t cc_minor;
    int32_t max_smem_per_sm;
    int32_t max_smem_per_block_optin;
    int32_t managed_memory;
    int32_t concurrent_managed_access;
    int32_t pageable_memory_access;
    int32_t pageable_uses_host_page_tables;
    int32_t vmm_supported;
    uint64_t total_global_mem;
    uint64_t l2_cache_bytes;
    char name[256];
} BrtDeviceProps;

int32_t brt_cuda_driver_init(void);
int32_t brt_cuda_get_device_count(int32_t *out_count);
int32_t brt_cuda_query_device(int32_t device_id, BrtDeviceProps *out_props);
int32_t brt_cuda_mem_get_info(int32_t device_id, size_t *out_free, size_t *out_total);
const char *brt_cuda_runtime_error_string(int32_t err);
const char *brt_cuda_driver_error_string(int32_t err);

/* Context & synchronization */
int32_t brt_cuda_set_device(int32_t device_id);
int32_t brt_cuda_stream_create_non_blocking(int32_t device_id, void **out_stream);
int32_t brt_cuda_stream_destroy(int32_t device_id, void *stream);
int32_t brt_cuda_stream_synchronize(int32_t device_id, void *stream);
int32_t brt_cuda_stream_wait_event(int32_t device_id, void *stream, void *event);

int32_t brt_cuda_event_create(int32_t device_id, int32_t disable_timing, void **out_event);
int32_t brt_cuda_event_destroy(int32_t device_id, void *event);
int32_t brt_cuda_event_record(int32_t device_id, void *event, void *stream);
/* Returns 0 on complete, 1 on pending (cudaErrorNotReady), negative on error */
int32_t brt_cuda_event_query(int32_t device_id, void *event, int32_t *out_cuda_err);
int32_t brt_cuda_event_synchronize(int32_t device_id, void *event);
int32_t brt_cuda_event_elapsed_ms(float *out_ms, void *start_ev, void *end_ev);

/* Managed memory path (integrated GPU e.g. GB10) */
int32_t brt_cuda_malloc_managed(int32_t device_id, size_t bytes, void **out_ptr);
int32_t brt_cuda_free(int32_t device_id, void *ptr);
int32_t brt_cuda_mem_advise_read_mostly(int32_t device_id, const void *ptr, size_t bytes, int32_t enable);
int32_t brt_cuda_mem_prefetch_async(int32_t device_id, const void *ptr, size_t bytes, void *stream);

/* Discrete device malloc (mainly for accounting tests & comparison) */
int32_t brt_cuda_malloc_device(int32_t device_id, size_t bytes, void **out_ptr);

/* Host pinned staging memory */
int32_t brt_cuda_host_alloc(int32_t device_id, size_t bytes, void **out_ptr);
int32_t brt_cuda_free_host(int32_t device_id, void *ptr);

/* Async copy / memset helpers (for tests & initialization) */
int32_t brt_cuda_memset_async(int32_t device_id, void *ptr, int32_t value, size_t bytes, void *stream);
int32_t brt_cuda_memcpy_async(
    int32_t device_id,
    void *dst,
    const void *src,
    size_t bytes,
    int32_t kind, /* 0=HtoH, 1=HtoD, 2=DtoH, 3=DtoD */
    void *stream);

/* Driver virtual memory management (discrete GPU path, cuMem*) */
int32_t brt_cu_mem_get_granularity(int32_t device_id, size_t *out_granularity);
int32_t brt_cu_mem_address_reserve(uint64_t *out_va, size_t size, size_t alignment);
int32_t brt_cu_mem_address_free(uint64_t va, size_t size);
int32_t brt_cu_mem_create(int32_t device_id, size_t size, uint64_t *out_handle);
int32_t brt_cu_mem_map(uint64_t va, size_t size, uint64_t handle);
int32_t brt_cu_mem_set_access_rw(int32_t device_id, uint64_t va, size_t size);
int32_t brt_cu_mem_unmap(uint64_t va, size_t size);
int32_t brt_cu_mem_release(uint64_t handle);

#ifdef __cplusplus
}
#endif

#endif /* BRANCHRT_CUDA_SHIM_H */
