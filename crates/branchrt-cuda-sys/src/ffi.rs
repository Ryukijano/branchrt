//! Thin FFI declarations to `csrc/branchrt_cuda_shim.c` (gated on `cfg(has_cuda)`).

#[cfg(has_cuda)]
use std::ffi::{c_char, c_void, CStr};

#[cfg(has_cuda)]
use crate::error::CudaError;

/// C-ABI mirror of `BrtDeviceProps` in `csrc/branchrt_cuda_shim.h`.
#[cfg(has_cuda)]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RawDeviceProps {
    pub device_id: i32,
    pub integrated: i32,
    pub sm_count: i32,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub max_smem_per_sm: i32,
    pub max_smem_per_block_optin: i32,
    pub managed_memory: i32,
    pub concurrent_managed_access: i32,
    pub pageable_memory_access: i32,
    pub pageable_uses_host_page_tables: i32,
    pub vmm_supported: i32,
    pub total_global_mem: u64,
    pub l2_cache_bytes: u64,
    pub name: [c_char; 256],
}

#[cfg(has_cuda)]
extern "C" {
    pub(crate) fn brt_cuda_driver_init() -> i32;
    pub(crate) fn brt_cuda_get_device_count(out_count: *mut i32) -> i32;
    pub(crate) fn brt_cuda_query_device(device_id: i32, out_props: *mut RawDeviceProps) -> i32;
    pub(crate) fn brt_cuda_mem_get_info(
        device_id: i32,
        out_free: *mut usize,
        out_total: *mut usize,
    ) -> i32;
    pub(crate) fn brt_cuda_runtime_error_string(err: i32) -> *const c_char;
    pub(crate) fn brt_cuda_driver_error_string(err: i32) -> *const c_char;

    pub(crate) fn brt_cuda_stream_create_non_blocking(
        device_id: i32,
        out_stream: *mut *mut c_void,
    ) -> i32;
    pub(crate) fn brt_cuda_stream_destroy(device_id: i32, stream: *mut c_void) -> i32;
    pub(crate) fn brt_cuda_stream_synchronize(device_id: i32, stream: *mut c_void) -> i32;
    pub(crate) fn brt_cuda_stream_wait_event(
        device_id: i32,
        stream: *mut c_void,
        event: *mut c_void,
    ) -> i32;

    pub(crate) fn brt_cuda_event_create(
        device_id: i32,
        disable_timing: i32,
        out_event: *mut *mut c_void,
    ) -> i32;
    pub(crate) fn brt_cuda_event_destroy(device_id: i32, event: *mut c_void) -> i32;
    pub(crate) fn brt_cuda_event_record(
        device_id: i32,
        event: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    pub(crate) fn brt_cuda_event_query(
        device_id: i32,
        event: *mut c_void,
        out_cuda_err: *mut i32,
    ) -> i32;
    pub(crate) fn brt_cuda_event_synchronize(device_id: i32, event: *mut c_void) -> i32;
    pub(crate) fn brt_cuda_event_elapsed_ms(
        out_ms: *mut f32,
        start_ev: *mut c_void,
        end_ev: *mut c_void,
    ) -> i32;

    pub(crate) fn brt_cuda_malloc_managed(
        device_id: i32,
        bytes: usize,
        out_ptr: *mut *mut c_void,
    ) -> i32;
    pub(crate) fn brt_cuda_free(device_id: i32, ptr: *mut c_void) -> i32;
    pub(crate) fn brt_cuda_mem_advise_read_mostly(
        device_id: i32,
        ptr: *const c_void,
        bytes: usize,
        enable: i32,
    ) -> i32;
    pub(crate) fn brt_cuda_mem_prefetch_async(
        device_id: i32,
        ptr: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;

    pub(crate) fn brt_cuda_host_alloc(
        device_id: i32,
        bytes: usize,
        out_ptr: *mut *mut c_void,
    ) -> i32;
    pub(crate) fn brt_cuda_free_host(device_id: i32, ptr: *mut c_void) -> i32;

    pub(crate) fn brt_cuda_memset_async(
        device_id: i32,
        ptr: *mut c_void,
        value: i32,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    pub(crate) fn brt_cuda_memcpy_async(
        device_id: i32,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        kind: i32,
        stream: *mut c_void,
    ) -> i32;

    pub(crate) fn brt_cu_mem_get_granularity(device_id: i32, out_granularity: *mut usize) -> i32;
    pub(crate) fn brt_cu_mem_address_reserve(
        out_va: *mut u64,
        size: usize,
        alignment: usize,
    ) -> i32;
    pub(crate) fn brt_cu_mem_address_free(va: u64, size: usize) -> i32;
    pub(crate) fn brt_cu_mem_create(device_id: i32, size: usize, out_handle: *mut u64) -> i32;
    pub(crate) fn brt_cu_mem_map(va: u64, size: usize, handle: u64) -> i32;
    pub(crate) fn brt_cu_mem_set_access_rw(device_id: i32, va: u64, size: usize) -> i32;
    pub(crate) fn brt_cu_mem_unmap(va: u64, size: usize) -> i32;
    pub(crate) fn brt_cu_mem_release(handle: u64) -> i32;
}

/// Converts a non-zero CUDA runtime status code to [`CudaError::Runtime`].
#[cfg(has_cuda)]
pub(crate) fn check_rt(op: &'static str, code: i32) -> Result<(), CudaError> {
    if code == 0 {
        return Ok(());
    }
    // SAFETY: `brt_cuda_runtime_error_string` always returns a valid static NUL-terminated string.
    let message = unsafe {
        CStr::from_ptr(brt_cuda_runtime_error_string(code))
            .to_string_lossy()
            .into_owned()
    };
    Err(CudaError::Runtime { op, code, message })
}

/// Converts a non-zero CUDA driver status code to [`CudaError::Driver`].
#[cfg(has_cuda)]
pub(crate) fn check_cu(op: &'static str, code: i32) -> Result<(), CudaError> {
    if code == 0 {
        return Ok(());
    }
    // SAFETY: `brt_cuda_driver_error_string` always returns a valid static NUL-terminated string.
    let message = unsafe {
        CStr::from_ptr(brt_cuda_driver_error_string(code))
            .to_string_lossy()
            .into_owned()
    };
    Err(CudaError::Driver { op, code, message })
}

/// Returns a standard unavailability error on non-CUDA builds.
#[cfg(not(has_cuda))]
pub(crate) fn unavailable() -> CudaError {
    CudaError::Unavailable {
        reason: "branchrt-cuda-sys built without CUDA headers/libraries (or feature `cuda` off)"
            .into(),
    }
}
#[cfg(not(has_cuda))]
use crate::error::CudaError;
