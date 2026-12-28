//! Unit and hardware tests for `branchrt-cuda-sys`.
//!
//! Layout, ledger, and non-CUDA unavailability tests run everywhere; hardware
//! tests run automatically when compiled with `--features cuda` on a CUDA host.

use std::mem::{offset_of, size_of};

use branchrt_cuda_sys::{
    align_up, parse_dlpack_cuda_stream, producer_consumer_stream_handoff,
    validate_managed_tensor_versioned, AllocationLedger, CudaError, CudaStream, DlDataType,
    DlDevice, DlManagedTensorVersioned, DlPackVersion, DlTensor, DLPACK_FLAG_BITMASK_IS_COPIED,
    DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED, DLPACK_FLAG_BITMASK_READ_ONLY,
    DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION, K_DL_BOOL, K_DL_CUDA, K_DL_FLOAT,
};

#[test]
fn dlpack_1x_c_abi_layout_matches_upstream_header() {
    assert_eq!(DLPACK_MAJOR_VERSION, 1);
    assert_eq!(DLPACK_MINOR_VERSION, 3);
    assert_eq!(DLPACK_FLAG_BITMASK_READ_ONLY, 1);
    assert_eq!(DLPACK_FLAG_BITMASK_IS_COPIED, 2);
    assert_eq!(DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED, 4);
    assert_eq!(DlDataType::BOOL.code, 6);
    assert_eq!(DlDataType::BOOL.bits, 8);
    assert_eq!(DlDataType::BOOL.lanes, 1);
    assert_eq!(DlDataType::BOOL.itemsize_bytes(), 1);

    assert_eq!(size_of::<DlPackVersion>(), 8);
    assert_eq!(size_of::<DlDevice>(), 8);
    assert_eq!(size_of::<DlDataType>(), 4);
    assert_eq!(size_of::<DlTensor>(), 48);
    assert_eq!(size_of::<DlManagedTensorVersioned>(), 80);

    assert_eq!(offset_of!(DlManagedTensorVersioned, version), 0);
    assert_eq!(offset_of!(DlManagedTensorVersioned, manager_ctx), 8);
    assert_eq!(offset_of!(DlManagedTensorVersioned, deleter), 16);
    assert_eq!(offset_of!(DlManagedTensorVersioned, flags), 24);
    assert_eq!(offset_of!(DlManagedTensorVersioned, dl_tensor), 32);

    assert_eq!(offset_of!(DlTensor, data), 0);
    assert_eq!(offset_of!(DlTensor, device), 8);
    assert_eq!(offset_of!(DlTensor, ndim), 16);
    assert_eq!(offset_of!(DlTensor, dtype), 20);
    assert_eq!(offset_of!(DlTensor, shape), 24);
    assert_eq!(offset_of!(DlTensor, strides), 32);
    assert_eq!(offset_of!(DlTensor, byte_offset), 40);
}

fn managed_for_test(
    data: *mut std::ffi::c_void,
    dtype: DlDataType,
    shape: &mut [i64],
    strides: *mut i64,
    byte_offset: u64,
    flags: u64,
) -> DlManagedTensorVersioned {
    DlManagedTensorVersioned {
        version: DlPackVersion {
            major: DLPACK_MAJOR_VERSION,
            minor: DLPACK_MINOR_VERSION,
        },
        manager_ctx: std::ptr::null_mut(),
        deleter: None,
        flags,
        dl_tensor: DlTensor {
            data,
            device: DlDevice {
                device_type: K_DL_CUDA,
                device_id: 0,
            },
            ndim: shape.len() as i32,
            dtype,
            shape: shape.as_mut_ptr(),
            strides,
            byte_offset,
        },
    }
}

#[test]
fn versioned_import_validation_enforces_bool_strides_alignment_and_bounds() {
    // 16-byte aligned backing storage without touching CUDA.
    let mut backing = Box::new([0_u128; 8]); // 128 B
    let data = backing.as_mut_ptr().cast::<std::ffi::c_void>();
    let mut shape = [2_i64, 3];
    let mut strides = [3_i64, 1];
    let managed = managed_for_test(
        data,
        DlDataType::BOOL,
        &mut shape,
        strides.as_mut_ptr(),
        16,
        DLPACK_FLAG_BITMASK_READ_ONLY,
    );

    // SAFETY: `managed`, `shape`, `strides`, and `backing` are live for the call.
    let validated = unsafe { validate_managed_tensor_versioned(&managed, K_DL_CUDA, 0, 128, 16) }
        .expect("valid bool tensor must import");
    assert_eq!(validated.dtype.code, K_DL_BOOL);
    assert_eq!(validated.dtype.bits, 8);
    assert_eq!(validated.dtype.lanes, 1);
    assert_eq!(validated.numel, 6);
    assert_eq!(validated.data_bytes, 6);
    assert!(validated.read_only);

    // kDLBool is canonically (code=6, bits=8, lanes=1); the historical 1-bit
    // encoding is rejected rather than silently reinterpreted.
    let bad_bool = DlDataType {
        code: K_DL_BOOL,
        bits: 1,
        lanes: 1,
    };
    let managed_bad_bool =
        managed_for_test(data, bad_bool, &mut shape, strides.as_mut_ptr(), 16, 0);
    // SAFETY: same live backing metadata as above.
    assert!(
        unsafe { validate_managed_tensor_versioned(&managed_bad_bool, K_DL_CUDA, 0, 128, 16) }
            .is_err()
    );

    // DLPack >= 1.2 requires explicit strides when ndim != 0.
    let managed_null_strides = managed_for_test(
        data,
        DlDataType::BOOL,
        &mut shape,
        std::ptr::null_mut(),
        16,
        0,
    );
    // SAFETY: same live backing metadata as above.
    assert!(unsafe {
        validate_managed_tensor_versioned(&managed_null_strides, K_DL_CUDA, 0, 128, 16)
    }
    .is_err());

    // Misaligned effective addresses and out-of-bounds views fail closed.
    let managed_misaligned = managed_for_test(
        data,
        DlDataType::BOOL,
        &mut shape,
        strides.as_mut_ptr(),
        1,
        0,
    );
    // SAFETY: same live backing metadata as above.
    assert!(unsafe {
        validate_managed_tensor_versioned(&managed_misaligned, K_DL_CUDA, 0, 128, 16)
    }
    .is_err());
    // SAFETY: same live backing metadata as above.
    assert!(unsafe { validate_managed_tensor_versioned(&managed, K_DL_CUDA, 0, 21, 16) }.is_err());

    // Unknown flag bits are unsupported rather than silently ignored.
    let managed_unknown_flags = managed_for_test(
        data,
        DlDataType::BOOL,
        &mut shape,
        strides.as_mut_ptr(),
        16,
        1_u64 << 63,
    );
    // SAFETY: same live backing metadata as above.
    assert!(unsafe {
        validate_managed_tensor_versioned(&managed_unknown_flags, K_DL_CUDA, 0, 128, 16)
    }
    .is_err());

    // Non-contiguous layouts are valid DLPack but unsupported by BranchRT's
    // zero-copy import path, so they must fail closed (never .contiguous()).
    let mut noncontig_strides = [6_i64, 1];
    let managed_noncontig = managed_for_test(
        data,
        DlDataType {
            code: K_DL_FLOAT,
            bits: 32,
            lanes: 1,
        },
        &mut shape,
        noncontig_strides.as_mut_ptr(),
        0,
        0,
    );
    // SAFETY: same live backing metadata as above.
    assert!(
        unsafe { validate_managed_tensor_versioned(&managed_noncontig, K_DL_CUDA, 0, 128, 4) }
            .is_err()
    );
}

#[test]
fn dlpack_cuda_stream_values_parse_and_same_stream_handoff_is_noop() {
    // SAFETY: parse only wraps the integer as a non-owning stream handle; no CUDA
    // call is made in this host-only test.
    assert!(unsafe { parse_dlpack_cuda_stream(0, -1) }
        .unwrap()
        .is_none());
    // SAFETY: as above.
    assert!(unsafe { parse_dlpack_cuda_stream(0, 0) }.is_err());
    // SAFETY: as above.
    let legacy = unsafe { parse_dlpack_cuda_stream(0, 1) }.unwrap().unwrap();
    assert!(legacy.as_raw().is_null());
    // SAFETY: as above.
    let per_thread = unsafe { parse_dlpack_cuda_stream(0, 2) }.unwrap().unwrap();
    assert_eq!(per_thread.as_raw() as usize, 2);
    // SAFETY: as above.
    let borrowed = unsafe { parse_dlpack_cuda_stream(0, 7) }.unwrap().unwrap();
    assert_eq!(borrowed.as_raw() as usize, 7);

    // A same-stream producer/consumer handoff must skip without creating or
    // recording a CUDA event, which also makes it testable on CUDA-less hosts.
    let handoff = producer_consumer_stream_handoff(&borrowed, &borrowed).unwrap();
    assert!(handoff.skipped());

    if !branchrt_cuda_sys::has_cuda_backend() {
        let other = unsafe { CudaStream::borrow_raw(0, 9_usize as *mut std::ffi::c_void) };
        assert!(matches!(
            producer_consumer_stream_handoff(&borrowed, &other),
            Err(CudaError::Unavailable { .. })
        ));
    }
}

#[test]
fn ledger_enforces_hard_cap_atomically() {
    let ledger = AllocationLedger::new(1024);
    ledger.reserve(600).unwrap();
    let err = ledger.reserve(500).unwrap_err();
    assert!(matches!(
        err,
        CudaError::BudgetExceeded {
            requested_bytes: 500,
            used_bytes: 600,
            limit_bytes: 1024
        }
    ));
    assert_eq!(ledger.used_bytes(), 600);
    ledger.reserve(424).unwrap();
    assert_eq!(ledger.used_bytes(), 1024);
    assert_eq!(ledger.peak_bytes(), 1024);
    ledger.release(600);
    ledger.release(424);
    assert_eq!(ledger.used_bytes(), 0);
    assert_eq!(ledger.peak_bytes(), 1024);
}

#[test]
fn align_up_checks_zero_and_overflow() {
    assert_eq!(align_up(0, 4096).unwrap(), 0);
    assert_eq!(align_up(1, 4096).unwrap(), 4096);
    assert_eq!(align_up(4096, 4096).unwrap(), 4096);
    assert_eq!(align_up(4097, 4096).unwrap(), 8192);
    assert!(align_up(10, 0).is_err());
    assert!(align_up(usize::MAX, 4096).is_err());
}

#[cfg(not(has_cuda))]
#[test]
fn non_cuda_build_returns_unavailable_cleanly() {
    assert!(!branchrt_cuda_sys::has_cuda_backend());
    assert!(matches!(
        branchrt_cuda_sys::query_device(0),
        Err(CudaError::Unavailable { .. })
    ));
    assert!(matches!(
        branchrt_cuda_sys::CudaStream::new_non_blocking(0),
        Err(CudaError::Unavailable { .. })
    ));
    assert!(matches!(
        branchrt_cuda_sys::CudaEvent::new_disable_timing(0),
        Err(CudaError::Unavailable { .. })
    ));
}

#[cfg(has_cuda)]
mod gpu {
    use std::sync::{Arc, Mutex};

    use branchrt_cuda_sys::{
        dlpack_versioned_deleter, has_cuda_backend, mem_info, query_device, AllocationLedger,
        AllocationStrategy, CudaError, CudaEvent, CudaStream, DeleterStats, DeviceAllocation,
        DlDataType, EventStatus, ManagedAllocation, PinnedAllocation, RetirementRing, SlabLease,
        VmmAllocation, DLPACK_FLAG_BITMASK_READ_ONLY, K_DL_CUDA_MANAGED,
    };

    #[test]
    fn query_gb10_device_and_dispatch_strategy() {
        assert!(has_cuda_backend());
        let props = query_device(0).expect("query device 0");
        println!("DeviceProps: {props:#?}");
        assert!(props.sm_count > 0);
        if props.integrated {
            assert_eq!(
                props.allocation_strategy(),
                AllocationStrategy::IntegratedManaged
            );
            assert!(props.managed_memory);
        } else {
            assert_eq!(props.allocation_strategy(), AllocationStrategy::DiscreteVmm);
        }
        let info = mem_info(0).expect("mem_info");
        println!("MemInfo: {info:?}");
        assert!(info.total_bytes > 0);
        assert!(info.free_bytes <= info.total_bytes);
    }

    #[test]
    fn auto_alloc_managed_read_mostly_and_ledger_drain() {
        let ledger = Arc::new(AllocationLedger::new(64 * 1024 * 1024));
        let bytes = 4 * 1024 * 1024;
        let alloc = DeviceAllocation::allocate_auto(0, bytes, true, Arc::clone(&ledger))
            .expect("auto alloc");
        assert_eq!(ledger.used_bytes(), bytes as u64);
        assert!(!alloc.as_ptr().is_null());

        if let DeviceAllocation::Managed(ref m) = alloc {
            assert!(m.is_read_mostly());
            let stream = CudaStream::new_non_blocking(0).expect("stream");
            m.prefetch_to_device(&stream).expect("prefetch");
            stream.synchronize().expect("sync");
        }

        // Over-cap fails closed before touching CUDA.
        let over = DeviceAllocation::allocate_auto(0, 64 * 1024 * 1024, false, Arc::clone(&ledger));
        assert!(matches!(over, Err(CudaError::BudgetExceeded { .. })));

        drop(alloc);
        assert_eq!(ledger.used_bytes(), 0);
    }

    #[test]
    fn vmm_reserve_and_grow_keeps_base_va_stable() {
        let props = query_device(0).expect("query device 0");
        if !props.vmm_supported {
            println!("SKIP VMM test: device reports vmm_supported=false");
            return;
        }
        let ledger = Arc::new(AllocationLedger::new(64 * 1024 * 1024));
        let mut vmm = VmmAllocation::new(0, 2 * 1024 * 1024, 16 * 1024 * 1024, Arc::clone(&ledger))
            .expect("vmm reserve + map");
        let gran = vmm.granularity();
        let initial_va = vmm.va_base();
        let initial_mapped = vmm.mapped_bytes();
        assert!(initial_mapped >= 2 * 1024 * 1024);
        assert_eq!(initial_mapped % gran, 0);

        let stream = CudaStream::new_non_blocking(0).expect("stream");
        let added = vmm.grow(2 * 1024 * 1024).expect("vmm grow");
        assert_eq!(
            vmm.va_base(),
            initial_va,
            "VA base must remain stable across grow"
        );
        assert_eq!(vmm.mapped_bytes(), initial_mapped + added);
        assert_eq!(vmm.segment_count(), 2);
        assert_eq!(ledger.used_bytes(), vmm.mapped_bytes() as u64);

        // Verify both segments are writable via cudaMemsetAsync (no fault).
        let dev = DeviceAllocation::Vmm(vmm);
        dev.memset_async(0xA5, initial_mapped + added, &stream)
            .expect("memset across grown VMM segments");
        stream.synchronize().expect("sync");
        drop(dev);
        assert_eq!(ledger.used_bytes(), 0);
    }

    #[test]
    fn stream_event_retirement_ring_and_pinned_staging() {
        let ledger = Arc::new(AllocationLedger::new(32 * 1024 * 1024));
        let stream = CudaStream::new_non_blocking(0).expect("stream");
        let start = CudaEvent::new_with_timing(0).expect("start ev");
        let end = CudaEvent::new_with_timing(0).expect("end ev");

        let bytes = 4 * 1024 * 1024;
        let dev = DeviceAllocation::Managed(
            ManagedAllocation::new(0, bytes, Arc::clone(&ledger)).expect("managed alloc"),
        );
        let mut host = PinnedAllocation::new(0, bytes, Arc::clone(&ledger)).expect("pinned alloc");
        start.record(&stream).expect("record start");
        dev.memset_async(0x3C, bytes, &stream).expect("memset");
        host.copy_from_device_async(&dev, bytes, &stream)
            .expect("d2h");
        end.record(&stream).expect("record end");

        let gate = CudaEvent::new_disable_timing(0).expect("gate");
        gate.record(&stream).expect("record gate");

        let id = dev.id();
        let mut ring = RetirementRing::new(4).expect("ring");
        ring.push(id, gate, dev).expect("push");
        assert_eq!(ring.pending_len(), 1);
        assert_eq!(ledger.used_bytes(), (2 * bytes) as u64);

        let drained = ring.drain_blocking().expect("drain");
        assert_eq!(drained, 1);
        assert_eq!(ring.reclaimed_count(), 1);
        assert_eq!(end.query().unwrap(), EventStatus::Complete);
        let ms = start.elapsed_ms(&end).expect("elapsed");
        println!("4 MiB memset+D2H elapsed: {ms:.3} ms");

        // Verify copied byte value on host pinned buffer.
        // SAFETY: `stream` completed via `drain_blocking` above and `host` covers `bytes` bytes.
        let sample = unsafe { std::slice::from_raw_parts(host.as_ptr().cast::<u8>(), 64) };
        assert!(sample.iter().all(|&b| b == 0x3C));

        drop(host);
        assert_eq!(ledger.used_bytes(), 0);
    }

    #[test]
    fn dlpack_lease_guards_mutation_and_sets_explicit_strides_and_readonly() {
        let ledger = Arc::new(AllocationLedger::new(16 * 1024 * 1024));
        let ring = Arc::new(Mutex::new(RetirementRing::new(8).expect("ring")));
        let stats = Arc::new(DeleterStats::default());
        let alloc =
            DeviceAllocation::allocate_auto(0, 4096, false, Arc::clone(&ledger)).expect("alloc");
        let mut lease = SlabLease::new(alloc, Arc::clone(&ring), Arc::clone(&stats));

        // Exclusive unfrozen lease allows write guard.
        {
            let guard = lease.try_write_guard().expect("exclusive write");
            assert_eq!(guard.size_bytes(), 4096);
        }

        // Export DLPack 1.3 tensor; lease is now shared -> write guard must fail closed.
        let exported = lease
            .export_versioned(vec![4, 8, 16], None, DlDataType::F32, 0, false, None)
            .expect("export");
        assert_eq!(lease.strong_count(), 2);
        assert!(matches!(
            lease.try_write_guard(),
            Err(CudaError::MutatingSharedSlab {
                frozen: false,
                strong_count: 2,
                ..
            })
        ));
        {
            let raw = exported.as_ref();
            assert_eq!(raw.version.major, 1);
            assert_eq!(raw.version.minor, 3);
            assert_eq!(raw.flags, 0);
            assert!(!raw.dl_tensor.strides.is_null());
            // SAFETY: `raw.dl_tensor.strides` points to 3 initialized i64 elements while `exported` lives.
            let strides = unsafe { std::slice::from_raw_parts(raw.dl_tensor.strides, 3) };
            assert_eq!(strides, &[128, 16, 1]);
            assert_eq!(raw.dl_tensor.device.device_type, K_DL_CUDA_MANAGED);
        }

        // Invoke C-ABI deleter via raw pointer.
        let ptr = exported.into_raw();
        // SAFETY: `ptr` came from `ExportedDlTensor::into_raw`.
        unsafe { dlpack_versioned_deleter(ptr) };
        assert_eq!(
            stats
                .deleter_calls
                .load(std::sync::atomic::Ordering::Acquire),
            1
        );
        assert_eq!(lease.strong_count(), 1);

        // Null pointer deleter call must be a safe no-op.
        // SAFETY: null is explicitly accepted by `dlpack_versioned_deleter`.
        unsafe { dlpack_versioned_deleter(std::ptr::null_mut()) };

        // Freeze forces READ_ONLY even if caller passes read_only=false.
        lease.freeze();
        assert!(matches!(
            lease.try_write_guard(),
            Err(CudaError::MutatingSharedSlab { frozen: true, .. })
        ));
        let ro = lease
            .export_versioned(vec![16], None, DlDataType::F32, 0, false, None)
            .expect("export ro");
        assert_eq!(ro.as_ref().flags & DLPACK_FLAG_BITMASK_READ_ONLY, 1);
        drop(ro);
        drop(lease);
        assert_eq!(
            stats
                .freed_immediately
                .load(std::sync::atomic::Ordering::Acquire),
            1
        );
        assert_eq!(ledger.used_bytes(), 0);
    }
}
