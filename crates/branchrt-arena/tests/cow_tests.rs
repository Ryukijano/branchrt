//! Regression tests for shared copy-on-write ownership accounting (F3).

use std::thread;

use branchrt_arena::{
    Arena, ArenaConfig, ArenaHandle, BlockKey, CowBlockTable, CpuBackend, HandleKind,
    MockEventBackend, SlabRole,
};
use branchrt_core::{
    DType, DeviceArch, ErrorCode, ExecId, MemoryBuckets, MemoryLedgerConfig, StreamId,
};

fn fake_slab(slot: u32) -> ArenaHandle {
    ArenaHandle {
        slot,
        generation: 1,
        kind: HandleKind::Slab,
    }
}

fn block_key() -> BlockKey {
    BlockKey("kv.layer0.k".into())
}

fn test_arena(budget: u64) -> Arena<CpuBackend, MockEventBackend> {
    Arena::new(
        CpuBackend::new(),
        MockEventBackend::new(),
        ArenaConfig {
            ledger: MemoryLedgerConfig::new(DeviceArch::Gb10Sm121, budget, 0, Some(1 << 20))
                .unwrap(),
            staging_capacity_bytes: 1 << 20,
        },
    )
}

fn reclaim_now(
    arena: &mut Arena<CpuBackend, MockEventBackend>,
    stream: StreamId,
    slab: ArenaHandle,
) {
    arena.release_slab(slab, stream).unwrap();
    // Drain all recorded events: CoW clones stamp the copy event on both the
    // source and destination slabs' last_use, so every consumer record must
    // complete for reclamation to proceed (Invariant C3).
    arena.events_mut().complete_all();
    assert!(arena.reclaim_ready(slab).unwrap());
}

#[test]
fn multi_fork_write_release_reclaims_every_slab_exactly_once() {
    let mut arena = test_arena(1 << 20);
    let exec = ExecId::new(1);
    let stream = StreamId::new(0);
    let baseline = MemoryBuckets::zero();

    let shared = arena.alloc_slab(exec, SlabRole::CowMutable, 128).unwrap();
    arena.slab_bytes_mut(shared).unwrap()[0] = 41;

    let key = block_key();
    let mut root = CowBlockTable::new();
    root.insert_private(key.clone(), shared, DType::F16, 128)
        .unwrap();

    // Forking through a child (not only through the root) must update every
    // table in the lineage. The old by-value count left the root at 2 here.
    let mut branch_a = root.fork_shared();
    let mut branch_b = branch_a.fork_shared();
    assert_eq!(root.get(&key).unwrap().refcount(), 3);
    assert_eq!(branch_a.get(&key).unwrap().refcount(), 3);
    assert_eq!(branch_b.get(&key).unwrap().refcount(), 3);
    assert!(root.needs_cow(&key).unwrap());
    assert!(branch_a.needs_cow(&key).unwrap());
    assert!(branch_b.needs_cow(&key).unwrap());

    // Writing branch_a copies into a private slab and detaches exactly one
    // reference to the shared slab; it is not yet the final reference.
    let private = arena.cow_clone_slab(exec, shared, stream).unwrap();
    let outcome = branch_a.cow_rebind(&key, private, DType::F16).unwrap();
    assert_eq!(outcome.old_slab, shared);
    assert_eq!(outcome.release, None);
    assert_eq!(branch_a.get(&key).unwrap().slab, private);
    assert_eq!(branch_a.get(&key).unwrap().refcount(), 1);
    assert!(!branch_a.needs_cow(&key).unwrap());
    assert_eq!(root.get(&key).unwrap().refcount(), 2);
    assert_eq!(branch_b.get(&key).unwrap().refcount(), 2);

    arena.slab_bytes_mut(private).unwrap()[0] = 7;
    assert_eq!(arena.slab_bytes(shared).unwrap()[0], 41);
    assert_eq!(arena.slab_bytes(private).unwrap()[0], 7);

    // Each table owns one reference. The penultimate release returns None;
    // the final release returns the shared slab exactly once.
    assert_eq!(root.release_ref(&key).unwrap(), None);
    assert_eq!(branch_b.release_ref(&key).unwrap(), Some(shared));
    reclaim_now(&mut arena, stream, shared);

    // The rebind-created private slab is independently owned and also drains.
    assert_eq!(branch_a.release_ref(&key).unwrap(), Some(private));
    reclaim_now(&mut arena, stream, private);

    assert_eq!(arena.slabs().len(), 0);
    arena.ledger().assert_zero_leak(&baseline).unwrap();
}

#[test]
fn release_is_per_table_and_double_release_cannot_underflow() {
    let key = block_key();
    let shared = fake_slab(10);
    let mut root = CowBlockTable::new();
    root.insert_private(key.clone(), shared, DType::F16, 128)
        .unwrap();
    let mut child = root.fork_shared();

    assert_eq!(root.release_ref(&key).unwrap(), None);
    // The reference is gone from root after the first successful release, so
    // a repeated release cannot decrement the shared count below zero.
    assert_eq!(
        root.release_ref(&key).unwrap_err().code(),
        ErrorCode::InvalidConfig
    );

    // Removing root's reference makes the child exclusive again.
    assert_eq!(child.get(&key).unwrap().refcount(), 1);
    assert!(!child.needs_cow(&key).unwrap());
    assert_eq!(child.release_ref(&key).unwrap(), Some(shared));
    assert_eq!(
        child.release_ref(&key).unwrap_err().code(),
        ErrorCode::InvalidConfig
    );
}

#[test]
fn frozen_private_rebind_reports_final_reference() {
    let key = block_key();
    let frozen = fake_slab(20);
    let private = fake_slab(21);
    let mut table = CowBlockTable::new();
    table
        .insert_private(key.clone(), frozen, DType::F16, 128)
        .unwrap();
    table.mark_frozen(&key).unwrap();
    assert!(table.needs_cow(&key).unwrap());

    // A frozen block requires CoW even when its table is the sole owner. The
    // outcome must explicitly report that the old reference hit zero.
    let outcome = table.cow_rebind(&key, private, DType::F16).unwrap();
    assert_eq!(outcome.old_slab, frozen);
    assert_eq!(outcome.release, Some(frozen));
    assert_eq!(table.get(&key).unwrap().slab, private);
    assert_eq!(table.get(&key).unwrap().refcount(), 1);
    assert!(!table.get(&key).unwrap().frozen);
    assert!(!table.needs_cow(&key).unwrap());
    assert_eq!(table.release_ref(&key).unwrap(), Some(private));
}

#[test]
fn failed_rebind_does_not_mutate_ownership() {
    let key = block_key();
    let shared = fake_slab(30);
    let new_slab = fake_slab(31);
    let mut root = CowBlockTable::new();
    root.insert_private(key.clone(), shared, DType::F16, 128)
        .unwrap();
    let mut child = root.fork_shared();

    assert_eq!(
        child
            .cow_rebind(&key, new_slab, DType::F32)
            .unwrap_err()
            .code(),
        ErrorCode::ShapeOrStrideMismatch
    );
    assert_eq!(root.get(&key).unwrap().refcount(), 2);
    assert_eq!(child.get(&key).unwrap().refcount(), 2);
    assert_eq!(child.get(&key).unwrap().slab, shared);

    // Rebinding to a slab already present in the table is not a fresh private
    // copy and fails before touching the old reference count.
    let err = child.cow_rebind(&key, shared, DType::F16).unwrap_err();
    assert_eq!(err.code(), ErrorCode::InvalidConfig);
    assert_eq!(root.get(&key).unwrap().refcount(), 2);
    assert_eq!(child.get(&key).unwrap().refcount(), 2);
}

#[test]
fn insert_rejects_duplicate_key_or_slab_instead_of_overwriting_ownership() {
    let key = block_key();
    let other_key = BlockKey("kv.layer0.v".into());
    let slab = fake_slab(40);
    let other_slab = fake_slab(41);
    let mut table = CowBlockTable::new();
    table
        .insert_private(key.clone(), slab, DType::F16, 128)
        .unwrap();

    assert_eq!(
        table
            .insert_private(key.clone(), other_slab, DType::F16, 128)
            .unwrap_err()
            .code(),
        ErrorCode::InvalidConfig
    );
    assert_eq!(
        table
            .insert_private(other_key, slab, DType::F16, 128)
            .unwrap_err()
            .code(),
        ErrorCode::InvalidConfig
    );
    assert_eq!(table.get(&key).unwrap().slab, slab);
    assert_eq!(table.get(&key).unwrap().refcount(), 1);
    assert_eq!(table.len(), 1);
}

#[test]
fn dropping_nonfinal_table_unshares_surviving_table() {
    let key = block_key();
    let slab = fake_slab(50);
    let mut root = CowBlockTable::new();
    root.insert_private(key.clone(), slab, DType::F16, 128)
        .unwrap();

    {
        let child = root.fork_shared();
        assert_eq!(child.get(&key).unwrap().refcount(), 2);
        assert_eq!(root.get(&key).unwrap().refcount(), 2);
    }

    assert_eq!(root.get(&key).unwrap().refcount(), 1);
    assert!(!root.needs_cow(&key).unwrap());
    assert_eq!(root.release_ref(&key).unwrap(), Some(slab));
}

#[test]
fn concurrent_releases_report_exactly_one_final_reference() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CowBlockTable>();

    let key = block_key();
    let slab = fake_slab(60);
    let mut root = CowBlockTable::new();
    root.insert_private(key.clone(), slab, DType::F16, 128)
        .unwrap();
    let child_a = root.fork_shared();
    let child_b = root.fork_shared();

    let key_a = key.clone();
    let key_b = key.clone();
    let key_root = key;
    let release = move |mut table: CowBlockTable, key: BlockKey| table.release_ref(&key);

    let a = thread::spawn(move || release(child_a, key_a));
    let b = thread::spawn(move || release(child_b, key_b));
    let r = thread::spawn(move || release(root, key_root));

    let results = [a.join().unwrap(), b.join().unwrap(), r.join().unwrap()];
    let final_count = results
        .iter()
        .filter(|result| matches!(result, Ok(Some(s)) if *s == slab))
        .count();
    assert_eq!(final_count, 1);
    assert!(
        results
            .iter()
            .filter(|result| matches!(result, Ok(None)))
            .count()
            == 2
    );
}
