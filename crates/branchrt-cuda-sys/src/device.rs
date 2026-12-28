//! CUDA device probing and hardware-dispatched allocation strategy selection.

use crate::error::CudaError;
use crate::ffi;

/// Allocation path selected from `cudaDevAttrIntegrated`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AllocationStrategy {
    /// Discrete GPU (`integrated == 0`): `cuMemAddressReserve` / `cuMemCreate` / `cuMemMap`.
    DiscreteVmm,
    /// Integrated/unified GPU (`integrated == 1`, e.g., GB10): `cudaMallocManaged`.
    IntegratedManaged,
}

/// Device properties queried from CUDA runtime and driver APIs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceProps {
    /// Device ordinal.
    pub device_id: i32,
    /// Human-readable GPU name.
    pub name: String,
    /// True when GPU is integrated with host memory (`cudaDevAttrIntegrated == 1`).
    pub integrated: bool,
    /// Streaming multiprocessor count.
    pub sm_count: i32,
    /// Compute capability `(major, minor)`.
    pub compute_capability: (i32, i32),
    /// Maximum shared memory per SM in bytes.
    pub max_smem_per_sm: i32,
    /// Maximum opt-in shared memory per thread block in bytes.
    pub max_smem_per_block_optin: i32,
    /// Supports managed memory (`cudaDevAttrManagedMemory`).
    pub managed_memory: bool,
    /// Supports coherent concurrent managed access from CPU and GPU.
    pub concurrent_managed_access: bool,
    /// Supports coherent pageable memory access without `cudaHostRegister`.
    pub pageable_memory_access: bool,
    /// True if pageable memory access uses host page tables.
    pub pageable_uses_host_page_tables: bool,
    /// True if driver reports `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`.
    pub vmm_supported: bool,
    /// Total global device memory reported by `cudaDeviceProp::totalGlobalMem`.
    pub total_global_mem: u64,
    /// L2 cache size in bytes.
    pub l2_cache_bytes: u64,
}

impl DeviceProps {
    /// Returns the default hardware-dispatched allocation strategy for this device.
    #[must_use]
    pub const fn allocation_strategy(&self) -> AllocationStrategy {
        if self.integrated {
            AllocationStrategy::IntegratedManaged
        } else {
            AllocationStrategy::DiscreteVmm
        }
    }
}

/// Snapshot returned by `cudaMemGetInfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemInfo {
    /// Free bytes reported by CUDA.
    pub free_bytes: u64,
    /// Total bytes reported by CUDA.
    pub total_bytes: u64,
}

/// Initializes the CUDA driver API (`cuInit(0)`).
pub fn init_driver() -> Result<(), CudaError> {
    #[cfg(has_cuda)]
    {
        // SAFETY: `cuInit(0)` has no preconditions and is thread-safe per CUDA driver spec.
        let rc = unsafe { ffi::brt_cuda_driver_init() };
        ffi::check_cu("cuInit", rc)
    }
    #[cfg(not(has_cuda))]
    {
        Err(ffi::unavailable())
    }
}

/// Returns the number of CUDA-capable devices visible to this process.
pub fn device_count() -> Result<i32, CudaError> {
    #[cfg(has_cuda)]
    {
        let mut count = 0_i32;
        // SAFETY: `out_count` is a valid aligned mutable pointer for the duration of the call.
        let rc = unsafe { ffi::brt_cuda_get_device_count(&mut count) };
        ffi::check_rt("cudaGetDeviceCount", rc)?;
        Ok(count)
    }
    #[cfg(not(has_cuda))]
    {
        Err(ffi::unavailable())
    }
}

/// Queries hardware attributes and allocation capabilities for `device_id`.
pub fn query_device(device_id: i32) -> Result<DeviceProps, CudaError> {
    #[cfg(has_cuda)]
    {
        if device_id < 0 {
            return Err(CudaError::InvalidArg {
                detail: format!("negative device_id {device_id}"),
            });
        }
        init_driver()?;
        let mut raw = std::mem::MaybeUninit::<ffi::RawDeviceProps>::zeroed();
        // SAFETY: `raw` points to valid writable storage matching `BrtDeviceProps`.
        let rc = unsafe { ffi::brt_cuda_query_device(device_id, raw.as_mut_ptr()) };
        ffi::check_rt("brt_cuda_query_device", rc)?;
        // SAFETY: `brt_cuda_query_device` returned 0 after zero-initializing and populating `raw`.
        let raw = unsafe { raw.assume_init() };
        // SAFETY: shim always NUL-terminates `raw.name` at index 255.
        let name = unsafe { std::ffi::CStr::from_ptr(raw.name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        Ok(DeviceProps {
            device_id: raw.device_id,
            name,
            integrated: raw.integrated != 0,
            sm_count: raw.sm_count,
            compute_capability: (raw.cc_major, raw.cc_minor),
            max_smem_per_sm: raw.max_smem_per_sm,
            max_smem_per_block_optin: raw.max_smem_per_block_optin,
            managed_memory: raw.managed_memory != 0,
            concurrent_managed_access: raw.concurrent_managed_access != 0,
            pageable_memory_access: raw.pageable_memory_access != 0,
            pageable_uses_host_page_tables: raw.pageable_uses_host_page_tables != 0,
            vmm_supported: raw.vmm_supported != 0,
            total_global_mem: raw.total_global_mem,
            l2_cache_bytes: raw.l2_cache_bytes,
        })
    }
    #[cfg(not(has_cuda))]
    {
        let _ = device_id;
        Err(ffi::unavailable())
    }
}

/// Calls `cudaMemGetInfo` on `device_id`.
pub fn mem_info(device_id: i32) -> Result<MemInfo, CudaError> {
    #[cfg(has_cuda)]
    {
        let mut free = 0_usize;
        let mut total = 0_usize;
        // SAFETY: Both output pointers are valid writable locals.
        let rc = unsafe { ffi::brt_cuda_mem_get_info(device_id, &mut free, &mut total) };
        ffi::check_rt("cudaMemGetInfo", rc)?;
        Ok(MemInfo {
            free_bytes: free as u64,
            total_bytes: total as u64,
        })
    }
    #[cfg(not(has_cuda))]
    {
        let _ = device_id;
        Err(ffi::unavailable())
    }
}
