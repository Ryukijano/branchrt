//! Thin cdylib bridge exposing real `branchrt-cuda-sys` primitives to Python tests.

use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use branchrt_cuda_sys::{
    dlpack_versioned_deleter, AllocationLedger, CudaEvent, CudaStream, DeleterStats,
    DeviceAllocation, DlDataType, DlManagedTensorVersioned, EventStatus, RetirementRing,
    SlabLease, K_DL_CUDA,
};

pub struct BridgeCtx {
    ledger: Arc<AllocationLedger>,
    ring: Arc<Mutex<RetirementRing<DeviceAllocation>>>,
    stats: Arc<DeleterStats>,
}

pub struct BridgeSlab {
    lease: SlabLease,
}

#[no_mangle]
pub extern "C" fn brt_bridge_ctx_new(limit_bytes: u64, ring_cap: usize) -> *mut BridgeCtx {
    let Ok(ring) = RetirementRing::new(ring_cap) else {
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(BridgeCtx {
        ledger: Arc::new(AllocationLedger::new(limit_bytes)),
        ring: Arc::new(Mutex::new(ring)),
        stats: Arc::new(DeleterStats::default()),
    }))
}

#[no_mangle]
pub unsafe extern "C" fn brt_bridge_ctx_free(ctx: *mut BridgeCtx) {
    if !ctx.is_null() {
        drop(Box::from_raw(ctx));
    }
}

#[no_mangle]
pub unsafe extern "C" fn brt_bridge_slab_alloc(
    ctx: *mut BridgeCtx,
    device_id: i32,
    bytes: usize,
    read_mostly_prefix: i32,
) -> *mut BridgeSlab {
    if ctx.is_null() {
        return std::ptr::null_mut();
    }
    let c = &*ctx;
    let Ok(alloc) = DeviceAllocation::allocate_auto(
        device_id,
        bytes,
        read_mostly_prefix != 0,
        Arc::clone(&c.ledger),
    ) else {
        return std::ptr::null_mut();
    };
    let lease = SlabLease::new(alloc, Arc::clone(&c.ring), Arc::clone(&c.stats));
    Box::into_raw(Box::new(BridgeSlab { lease }))
}

#[no_mangle]
pub unsafe extern "C" fn brt_bridge_slab_free(slab: *mut BridgeSlab) {
    if !slab.is_null() {
        drop(Box::from_raw(slab));
    }
}

#[no_mangle]
pub unsafe extern "C" fn brt_bridge_slab_freeze(slab: *mut BridgeSlab) {
    if !slab.is_null() {
        (*slab).lease.freeze();
    }
}

#[no_mangle]
pub unsafe extern "C" fn brt_bridge_slab_ptr(slab: *const BridgeSlab) -> *mut c_void {
    if slab.is_null() {
        return std::ptr::null_mut();
    }
    (*slab).lease.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn brt_bridge_slab_device_type(slab: *const BridgeSlab) -> i32 {
    if slab.is_null() {
        return -1;
    }
    (*slab).lease.dlpack_device_type()
}

#[no_mangle]
pub unsafe extern "C" fn brt_bridge_slab_strong_count(slab: *const BridgeSlab) -> usize {
    if slab.is_null() {
        return 0;
    }
    (*slab).lease.strong_count()
}

/// Returns 0 if exclusive write guard succeeded, non-zero if rejected (frozen or shared).
#[no_mangle]
pub unsafe extern "C" fn brt_bridge_slab_try_write(slab: *mut BridgeSlab) -> i32 {
    if slab.is_null() {
        return -1;
    }
    match (*slab).lease.try_write_guard() {
        Ok(_) => 0,
        Err(_) => 1,
    }
}

/// Exports a DLPack 1.3 `DLManagedTensorVersioned*` (`f32` contiguous 1-D or 2-D).
/// `override_to_kdlcuda != 0` sets `device_type = kDLCUDA` for testing PyTorch compatibility
/// on unified-memory GB10 where `cudaMallocManaged` is normally `kDLCUDAManaged (13)`.
#[no_mangle]
pub unsafe extern "C" fn brt_bridge_export_f32_versioned(
    slab: *const BridgeSlab,
    dim0: i64,
    dim1: i64,
    read_only: i32,
    override_to_kdlcuda: i32,
) -> *mut DlManagedTensorVersioned {
    if slab.is_null() || dim0 <= 0 {
        return std::ptr::null_mut();
    }
    let shape = if dim1 > 0 {
        vec![dim0, dim1]
    } else {
        vec![dim0]
    };
    let dev_override = if override_to_kdlcuda != 0 {
        Some(K_DL_CUDA)
    } else {
        None
    };
    match (*slab).lease.export_versioned(
        shape,
        None,
        DlDataType::F32,
        0,
        read_only != 0,
        dev_override,
    ) {
        Ok(exp) => exp.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn brt_bridge_call_deleter(ptr: *mut DlManagedTensorVersioned) {
    dlpack_versioned_deleter(ptr);
}

#[no_mangle]
pub extern "C" fn brt_bridge_stream_new(device_id: i32) -> *mut CudaStream {
    match CudaStream::new_non_blocking(device_id) {
        Ok(s) => Box::into_raw(Box::new(s)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn brt_bridge_stream_raw(s: *const CudaStream) -> *mut c_void {
    if s.is_null() {
        std::ptr::null_mut()
    } else {
        (*s).as_raw()
    }
}

#[no_mangle]
pub unsafe extern "C" fn brt_bridge_stream_sync(s: *const CudaStream) -> i32 {
    if s.is_null() {
        return -1;
    }
    if (*s).synchronize().is_ok() {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub unsafe extern "C" fn brt_bridge_stream_free(s: *mut CudaStream) {
    if !s.is_null() {
        drop(Box::from_raw(s));
    }
}

#[no_mangle]
pub unsafe extern "C" fn brt_bridge_record_event_on_slab(
    slab: *const BridgeSlab,
    stream: *const CudaStream,
) -> *mut CudaEvent {
    if slab.is_null() || stream.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(ev_for_slab) = CudaEvent::new_disable_timing((*slab).lease.device_id()) else {
        return std::ptr::null_mut();
    };
    let Ok(ev_for_poll) = CudaEvent::new_disable_timing((*slab).lease.device_id()) else {
        return std::ptr::null_mut();
    };
    if ev_for_slab.record(&*stream).is_err() || ev_for_poll.record(&*stream).is_err() {
        return std::ptr::null_mut();
    }
    if (*slab).lease.record_consumer_event(ev_for_slab).is_err() {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(ev_for_poll))
}

/// Returns 0 complete, 1 pending, -1 error.
#[no_mangle]
pub unsafe extern "C" fn brt_bridge_event_query(ev: *const CudaEvent) -> i32 {
    if ev.is_null() {
        return -1;
    }
    match (*ev).query() {
        Ok(EventStatus::Complete) => 0,
        Ok(EventStatus::Pending) => 1,
        Err(_) => -1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn brt_bridge_event_sync(ev: *const CudaEvent) -> i32 {
    if ev.is_null() {
        return -1;
    }
    if (*ev).synchronize().is_ok() {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub unsafe extern "C" fn brt_bridge_event_free(ev: *mut CudaEvent) {
    if !ev.is_null() {
        drop(Box::from_raw(ev));
    }
}

#[no_mangle]
pub unsafe extern "C" fn brt_bridge_poll_reclaim(ctx: *mut BridgeCtx) -> i32 {
    if ctx.is_null() {
        return -1;
    }
    let Ok(mut ring) = (*ctx).ring.lock() else {
        return -1;
    };
    match ring.poll_reclaim() {
        Ok(ids) => ids.len() as i32,
        Err(_) => -1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn brt_bridge_drain_reclaim(ctx: *mut BridgeCtx) -> i32 {
    if ctx.is_null() {
        return -1;
    }
    let Ok(mut ring) = (*ctx).ring.lock() else {
        return -1;
    };
    match ring.drain_blocking() {
        Ok(n) => n as i32,
        Err(_) => -1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn brt_bridge_get_stats(
    ctx: *const BridgeCtx,
    out_vals: *mut u64,
) -> i32 {
    if ctx.is_null() || out_vals.is_null() {
        return -1;
    }
    let c = &*ctx;
    let Ok(ring) = c.ring.lock() else {
        return -1;
    };
    let slice = std::slice::from_raw_parts_mut(out_vals, 8);
    slice[0] = c.ledger.used_bytes();
    slice[1] = c.ledger.peak_bytes();
    slice[2] = ring.pending_len() as u64;
    slice[3] = ring.reclaimed_count();
    slice[4] = c.stats.deleter_calls.load(Ordering::Acquire);
    slice[5] = c.stats.freed_immediately.load(Ordering::Acquire);
    slice[6] = c.stats.deferred_to_retirement.load(Ordering::Acquire);
    slice[7] = c.stats.sync_fallback_on_full_ring.load(Ordering::Acquire);
    0
}
