//! Integration tests for `branchrt-arena`: handles, prefix immutability,
//! CoW refcounts, ring wraparound, staging policy, event-ordered
//! reclamation, zero-leak accounting, and DLPack validation.

use branchrt_arena::{
    Arena, ArenaConfig, ArenaHandle, BlockKey, CowBlockTable, CpuBackend, DlDeviceType,
    DlTensorSpec, HandleKind, HandleTable, MockEventBackend, RingBuffer, SlabRole,
    DLPACK_FLAG_BITMASK_READ_ONLY,
};
use branchrt_core::{
    BranchError, DType, DeviceArch, ErrorCode, ExecId, MemoryBuckets, MemoryLedgerConfig, StreamId,
    TransferPolicy,
};

fn config(budget: u64, staging_cap: usize) -> ArenaConfig {
    ArenaConfig {
        ledger: MemoryLedgerConfig::new(DeviceArch::Gb10Sm121, budget, 0, Some(1 << 20)).unwrap(),
        staging_capacity_bytes: staging_cap,
    }
}

fn arena(budget: u64) -> Arena<CpuBackend, MockEventBackend> {
    Arena::new(
        CpuBackend::new(),
        MockEventBackend::new(),
        config(budget, 1 << 20),
    )
}

// --- generational handles (C1) ------------------------------------------------

#[test]
fn generation_checked_handles_reject_stale() {
    let mut t: HandleTable<u32> = HandleTable::new(HandleKind::Slab);
    let h = t.insert(10);
    assert_eq!(*t.get(h).unwrap(), 10);
    t.remove(h).unwrap();

    // Stale handle after removal.
    let err = t.get(h).unwrap_err();
    assert_eq!(err.code(), ErrorCode::HandleExpired);

    // ABA: reused slot bumps generation, old handle stays rejected.
    let h2 = t.insert(20);
    assert_eq!(h2.slot, h.slot);
    assert_ne!(h2.generation, h.generation);
    assert_eq!(t.get(h).unwrap_err().code(), ErrorCode::HandleExpired);
    assert_eq!(*t.get(h2).unwrap(), 20);

    // Forged generation is rejected.
    let forged = ArenaHandle {
        slot: h2.slot,
        generation: h2.generation + 7,
        kind: HandleKind::Slab,
    };
    assert_eq!(t.get(forged).unwrap_err().code(), ErrorCode::HandleExpired);
}

#[test]
fn wrong_handle_kind_rejected() {
    let mut t: HandleTable<u32> = HandleTable::new(HandleKind::Slab);
    let mut h = t.insert(1);
    h.kind = HandleKind::Prefix;
    assert_eq!(t.get(h).unwrap_err().code(), ErrorCode::InvalidConfig);
}

// --- immutable prefix (C2) ----------------------------------------------------

#[test]
fn frozen_prefix_denies_mutation() {
    let mut a = arena(1 << 20);
    let exec = ExecId::new(1);
    let stream = StreamId::new(0);
    let slab = a.alloc_slab(exec, SlabRole::ImmutablePrefix, 256).unwrap();
    a.slab_bytes_mut(slab)
        .unwrap()
        .copy_from_slice(&[7_u8; 256]);

    let prefix = a.freeze_prefix(slab).unwrap();
    assert_eq!(prefix.read(a.slabs()).unwrap(), &[7_u8; 256]);
    assert!(prefix.write(a.slabs_mut()).is_err());
    // Direct mutable slab access also fails closed.
    assert_eq!(
        a.slab_bytes_mut(slab).unwrap_err().code(),
        ErrorCode::InvalidConfig
    );

    // CoW clone produces a private mutable slab with identical bytes.
    let dst = a
        .cow_clone_slab(exec, prefix.slab_handle(), stream)
        .unwrap();
    a.slab_bytes_mut(dst).unwrap()[0] = 9;
    assert_eq!(a.slab_bytes(prefix.slab_handle()).unwrap()[0], 7);
    assert_eq!(a.slab_bytes(dst).unwrap()[0], 9);
}

// --- copy-on-write refcounts --------------------------------------------------

#[test]
fn cow_shared_blocks_copy_only_on_write() {
    let mut table = CowBlockTable::new();
    let fake_slab = ArenaHandle {
        slot: 0,
        generation: 1,
        kind: HandleKind::Slab,
    };
    let key = BlockKey("kv.layer0.k".into());
    table
        .insert_private(key.clone(), fake_slab, DType::F16, 128)
        .unwrap();
    table.mark_frozen(&key).unwrap();

    let mut child = table.fork_shared();
    assert_eq!(table.get(&key).unwrap().refcount(), 2);
    assert!(table.needs_cow(&key).unwrap());
    assert!(child.needs_cow(&key).unwrap());

    // Silent dtype change on rebind is forbidden (M3).
    let new_slab = ArenaHandle {
        slot: 1,
        generation: 1,
        kind: HandleKind::Slab,
    };
    assert_eq!(
        child
            .cow_rebind(&key, new_slab, DType::F32)
            .unwrap_err()
            .code(),
        ErrorCode::ShapeOrStrideMismatch
    );

    let outcome = child.cow_rebind(&key, new_slab, DType::F16).unwrap();
    assert_eq!(outcome.old_slab, fake_slab);
    assert_eq!(outcome.release, None);
    assert!(!child.needs_cow(&key).unwrap());
    assert_eq!(child.get(&key).unwrap().refcount(), 1);

    // Rebinding an already-private block is rejected (caller must write in place).
    assert!(child.cow_rebind(&key, fake_slab, DType::F16).is_err());

    // The child detached one reference during rebind, so releasing the parent
    // is already the final reference to the original slab.
    assert_eq!(table.release_ref(&key).unwrap(), Some(fake_slab));
    assert!(table.release_ref(&key).is_err());
}

// --- ring buffer ---------------------------------------------------------------

#[test]
fn ring_wraparound_evicts_oldest_in_place() {
    let mut r = RingBuffer::new(3, 4).unwrap();
    for i in 0_u8..5 {
        let (_, evicted) = r.push(&[i; 4]).unwrap();
        if i < 3 {
            assert_eq!(evicted, None);
        }
    }
    assert_eq!(r.len(), 3);
    assert_eq!(r.appended(), 5);
    // Chronological order: 2,3,4 — slots 0,1 were overwritten by 3,4.
    let seq: Vec<u8> = r.iter_chronological().map(|s| s[0]).collect();
    assert_eq!(seq, vec![2, 3, 4]);
    assert_eq!(r.get_recent(0).unwrap()[0], 4);
    assert_eq!(r.get_recent(2).unwrap()[0], 2);
    assert!(r.get_recent(3).is_err());

    // Wrong-size write and degenerate configs fail closed.
    assert_eq!(
        r.push(&[0; 3]).unwrap_err().code(),
        ErrorCode::ShapeOrStrideMismatch
    );
    assert!(RingBuffer::new(0, 4).is_err());
    assert!(RingBuffer::new(3, 0).is_err());
}

// --- ledger admission (M1/M2) --------------------------------------------------

#[test]
fn ledger_admission_fails_closed_before_alloc() {
    let mut a = arena(1024);
    let exec = ExecId::new(1);
    a.alloc_slab(exec, SlabRole::CowMutable, 600).unwrap();
    let err = a.alloc_slab(exec, SlabRole::CowMutable, 600).unwrap_err();
    assert_eq!(err.code(), ErrorCode::InsufficientMemoryBudget);
    match err {
        BranchError::InsufficientMemoryBudget {
            required_bytes,
            available_bytes,
            unified_memory,
            ..
        } => {
            assert_eq!(required_bytes, 1200);
            assert_eq!(available_bytes, 1024);
            assert!(unified_memory); // Gb10Sm121 counts staging toward ceiling.
        }
        other => panic!("{other:?}"),
    }
    // Rejected admission allocated nothing.
    assert_eq!(a.ledger().active_buckets().cow_mutable_bytes, 600);
}

// --- pinned staging (H2) -------------------------------------------------------

#[test]
fn staging_requires_explicit_policy_and_stays_bounded() {
    let mut a = arena(1 << 20);
    let exec = ExecId::new(1);
    let stream = StreamId::new(0);

    // DeviceOnly: any host copy is a typed error (H1/H2).
    let err = a
        .lease_staging(&TransferPolicy::DeviceOnly, "dtoh", exec, 16)
        .unwrap_err();
    match err {
        BranchError::UnexpectedHostCopy { op, bytes, .. } => {
            assert_eq!(op, "dtoh");
            assert_eq!(bytes, 16);
        }
        other => panic!("{other:?}"),
    }

    // Over policy max_bytes is rejected even when staging is allowed.
    let policy = TransferPolicy::AllowStagedCopy { max_bytes: 32 };
    assert!(a.lease_staging(&policy, "dtoh", exec, 64).is_err());

    // Within policy: lease accounted in HostPinnedStaging bucket, then release
    // remains event-gated even on the synchronous CPU backend.
    let lease = a.lease_staging(&policy, "dtoh", exec, 16).unwrap();
    assert_eq!(a.ledger().active_buckets().host_pinned_staging_bytes, 16);
    let gate = a.release_staging(stream, lease).unwrap();
    assert_eq!(a.ledger().active_buckets().host_pinned_staging_bytes, 0);
    assert_eq!(
        a.ledger()
            .pending_release_buckets()
            .host_pinned_staging_bytes,
        16
    );
    assert!(!a.staging().is_drained());
    a.events_mut().complete(gate).unwrap();
    assert_eq!(a.reclaim_staging_ready().unwrap(), 1);
    assert!(a.staging().is_drained());
}

// --- event-ordered reclamation (C3/M4) + zero-leak ------------------------------

#[test]
fn reclamation_waits_for_events_then_drains_to_zero() {
    let mut a = arena(1 << 20);
    let exec = ExecId::new(1);
    let stream = StreamId::new(0);
    let baseline = MemoryBuckets::zero();

    let slab = a.alloc_slab(exec, SlabRole::CowMutable, 512).unwrap();
    let use_ev = a.record_use(slab, stream).unwrap();

    let gate = a.release_slab(slab, stream).unwrap();
    // Bytes moved to pending_release — still charged.
    assert_eq!(a.ledger().pending_release_buckets().cow_mutable_bytes, 512);

    // Gate pending → no reclaim; complete gate but use event pending → still none.
    assert!(!a.reclaim_ready(slab).unwrap());
    a.events_mut().complete(gate).unwrap();
    assert!(!a.reclaim_ready(slab).unwrap());
    a.events_mut().complete(use_ev).unwrap();

    assert!(a.reclaim_ready(slab).unwrap());
    // Zero-leak: active and pending buckets both drained (M4 bar).
    a.ledger().assert_zero_leak(&baseline).unwrap();
    // Handle is now expired.
    assert_eq!(
        a.slabs().get(slab).unwrap_err().code(),
        ErrorCode::HandleExpired
    );
}

#[test]
fn double_release_and_reclaim_without_release_fail() {
    let mut a = arena(1 << 20);
    let exec = ExecId::new(1);
    let stream = StreamId::new(0);
    let slab = a.alloc_slab(exec, SlabRole::Transient, 64).unwrap();

    a.release_slab(slab, stream).unwrap();
    assert_eq!(
        a.release_slab(slab, stream).unwrap_err().code(),
        ErrorCode::InvalidConfig
    );

    let slab2 = a.alloc_slab(exec, SlabRole::Transient, 64).unwrap();
    assert_eq!(
        a.reclaim_ready(slab2).unwrap_err().code(),
        ErrorCode::InvalidConfig
    );
}

// --- DLPack descriptor validation (D2/D3) --------------------------------------

#[test]
fn dlpack_import_validation_fails_closed() {
    let spec = DlTensorSpec::contiguous(DlDeviceType::Cuda, 0, DType::F16, vec![2, 4]);
    spec.validate_import(DlDeviceType::Cuda, 0, DType::F16, 16)
        .unwrap_err(); // alignment 2 < 16

    let mut spec = DlTensorSpec::contiguous(DlDeviceType::Cuda, 0, DType::F16, vec![2, 4]);
    spec.alignment = 128;
    spec.validate_import(DlDeviceType::Cuda, 0, DType::F16, 16)
        .unwrap();
    // Wrong device/dtype/non-contiguous strides all fail closed.
    assert!(spec
        .validate_import(DlDeviceType::Cpu, 0, DType::F16, 16)
        .is_err());
    assert!(spec
        .validate_import(DlDeviceType::Cuda, 1, DType::F16, 16)
        .is_err());
    assert!(spec
        .validate_import(DlDeviceType::Cuda, 0, DType::F32, 16)
        .is_err());
    spec.strides = Some(vec![8, 1]); // non-contiguous (expected [4,1])
    assert!(spec
        .validate_import(DlDeviceType::Cuda, 0, DType::F16, 16)
        .is_err());
    spec.strides = Some(vec![4, 1]);
    spec.validate_import(DlDeviceType::Cuda, 0, DType::F16, 16)
        .unwrap();

    // Read-only prefix export sets the read-only flag (D3).
    let ro = spec.clone().with_read_only();
    assert_eq!(ro.export_flags(), DLPACK_FLAG_BITMASK_READ_ONLY);
    assert_eq!(spec.export_flags(), 0);

    assert_eq!(DlDeviceType::from_code(2).unwrap(), DlDeviceType::Cuda);
    assert!(DlDeviceType::from_code(99).is_err());
}
