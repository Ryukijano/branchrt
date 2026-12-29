//! Regression tests for audit item F10: async staging release, backend-routed
//! CoW clones, bounded `Slab::last_use`, and drop-safe slab reclamation.

use branchrt_arena::{
    new_release_queue, Arena, ArenaConfig, BlockKey, Buffer, CowBlockTable, CpuBackend,
    MemoryBackend, MockEventBackend, SlabRole,
};
use branchrt_core::{
    BranchError, DType, DeviceArch, ExecId, MemoryBuckets, MemoryLedgerConfig, StreamId,
    TransferPolicy,
};

fn config(budget: u64, staging_cap: usize) -> ArenaConfig {
    ArenaConfig {
        ledger: MemoryLedgerConfig::new(DeviceArch::Gb10Sm121, budget, 0, Some(1 << 20)).unwrap(),
        staging_capacity_bytes: staging_cap,
    }
}

fn arena<B: MemoryBackend>(budget: u64, backend: B) -> Arena<B, MockEventBackend> {
    Arena::new(backend, MockEventBackend::new(), config(budget, 1 << 20))
}

// --- F10b: staging release is event-gated, not synchronous ---------------------

#[test]
fn begin_release_staging_reserves_until_gate_completes() {
    let mut a = arena(1 << 20, CpuBackend::new());
    let exec = ExecId::new(1);
    let stream = StreamId::new(0);
    let policy = TransferPolicy::AllowStagedCopy { max_bytes: 64 };

    let lease = a.lease_staging(&policy, "dtoh", exec, 32).unwrap();
    assert_eq!(a.staging().used_bytes(), 32);
    assert_eq!(a.staging().live_leases(), 1);

    let gate = a.begin_release_staging(stream, lease).unwrap();

    // Pending gate: pool counters AND ledger bucket must stay charged — the
    // buffer may still be the target of an in-flight async copy.
    assert_eq!(a.staging().pending_len(), 1);
    assert_eq!(a.staging().used_bytes(), 32);
    assert_eq!(a.staging().live_leases(), 1);
    assert_eq!(
        a.ledger()
            .pending_release_buckets()
            .host_pinned_staging_bytes,
        32
    );
    assert_eq!(a.ledger().active_buckets().host_pinned_staging_bytes, 0);

    // Reclaim while pending frees nothing.
    assert_eq!(a.reclaim_staging_ready().unwrap(), 0);
    assert_eq!(a.staging().used_bytes(), 32);
    assert_eq!(
        a.ledger()
            .pending_release_buckets()
            .host_pinned_staging_bytes,
        32
    );

    // Gate completes: counters, backend buffer, and reservation all drain.
    a.events_mut().complete(gate).unwrap();
    assert_eq!(a.reclaim_staging_ready().unwrap(), 1);
    assert_eq!(a.staging().used_bytes(), 0);
    assert_eq!(a.staging().live_leases(), 0);
    assert_eq!(a.staging().pending_len(), 0);
    assert!(a.staging().is_drained());
    assert_eq!(
        a.ledger()
            .pending_release_buckets()
            .host_pinned_staging_bytes,
        0
    );
    a.ledger().assert_zero_leak(&MemoryBuckets::zero()).unwrap();

    // A second drain is a no-op.
    assert_eq!(a.reclaim_staging_ready().unwrap(), 0);
}

#[test]
fn release_staging_entry_point_is_event_gated() {
    // The legacy entry point now uses the same async-safe path as
    // `begin_release_staging`; no public arena path frees staging inline.
    let mut a = arena(1 << 20, CpuBackend::new());
    let exec = ExecId::new(1);
    let stream = StreamId::new(0);
    let policy = TransferPolicy::AllowStagedCopy { max_bytes: 64 };

    let lease = a.lease_staging(&policy, "dtoh", exec, 16).unwrap();
    let gate = a.release_staging(stream, lease).unwrap();
    assert!(!a.staging().is_drained());
    assert_eq!(
        a.ledger()
            .pending_release_buckets()
            .host_pinned_staging_bytes,
        16
    );
    assert_eq!(a.reclaim_staging_ready().unwrap(), 0);
    a.events_mut().complete(gate).unwrap();
    assert_eq!(a.reclaim_staging_ready().unwrap(), 1);
    assert!(a.staging().is_drained());
    assert_eq!(a.ledger().occupied_accounted_bytes().unwrap(), 0);
}

// --- F10c: cow_clone_slab goes through the backend, not host slices ------------

/// Backend wrapper that counts `copy_device_to_device` dispatches so the test
/// can prove the clone passed through the backend rather than `.to_vec()`.
#[derive(Debug, Default)]
struct CountingBackend {
    inner: CpuBackend,
    copies: usize,
    fail_copy: bool,
}

impl CountingBackend {
    fn new() -> Self {
        Self::default()
    }
    fn failing() -> Self {
        Self {
            fail_copy: true,
            ..Self::default()
        }
    }
    fn copies(&self) -> usize {
        self.copies
    }
}

impl MemoryBackend for CountingBackend {
    fn alloc_device(&mut self, bytes: usize) -> Result<Buffer, BranchError> {
        self.inner.alloc_device(bytes)
    }
    fn alloc_host_pinned(&mut self, bytes: usize) -> Result<Buffer, BranchError> {
        self.inner.alloc_host_pinned(bytes)
    }
    fn free(&mut self, buffer: Buffer) -> Result<(), BranchError> {
        self.inner.free(buffer)
    }
    fn copy_device_to_device(
        &mut self,
        src: &Buffer,
        dst: &mut Buffer,
        stream: StreamId,
    ) -> Result<(), BranchError> {
        self.copies += 1;
        if self.fail_copy {
            return Err(BranchError::BackendUnavailable {
                backend: "counting-cpu".into(),
                fallback: None,
            });
        }
        self.inner.copy_device_to_device(src, dst, stream)
    }
    fn name(&self) -> &'static str {
        "counting-cpu"
    }
}

#[test]
fn cow_clone_slab_dispatches_backend_copy_and_records_event() {
    let mut a = arena(1 << 20, CountingBackend::new());
    let exec = ExecId::new(1);
    let stream = StreamId::new(0);

    let src = a.alloc_slab(exec, SlabRole::CowMutable, 64).unwrap();
    a.slab_bytes_mut(src).unwrap().copy_from_slice(&[9_u8; 64]);

    let dst = a.cow_clone_slab(exec, src, stream).unwrap();

    // Exactly one backend dispatch; bytes landed device-side (no host path).
    assert_eq!(a.backend().copies(), 1);
    assert_eq!(a.slab_bytes(dst).unwrap(), &[9_u8; 64]);
    assert_eq!(a.slab_bytes(src).unwrap(), &[9_u8; 64]);

    // One stream event stamped on BOTH slabs' last_use (C3): neither may be
    // reclaimed while the copy may still be in flight.
    let src_use = &a.slabs().get(src).unwrap().last_use;
    let dst_use = &a.slabs().get(dst).unwrap().last_use;
    assert_eq!(src_use.len(), 1);
    assert_eq!(dst_use.len(), 1);
    assert_eq!(src_use[0].0, stream);
    assert_eq!(dst_use[0].0, stream);
    assert_eq!(src_use[0].1, dst_use[0].1);

    // The recorded event actually gates reclamation on the source slab too.
    let gate = a.release_slab(src, stream).unwrap();
    a.events_mut().complete(gate).unwrap();
    assert!(!a.reclaim_ready(src).unwrap()); // copy event still pending
    a.events_mut().complete_all();
    assert!(a.reclaim_ready(src).unwrap());
}

#[test]
fn failed_cow_copy_tracks_orphaned_destination_for_reclaim() {
    let mut a = arena(1 << 20, CountingBackend::failing());
    let exec = ExecId::new(1);
    let stream = StreamId::new(0);

    let src = a.alloc_slab(exec, SlabRole::CowMutable, 64).unwrap();
    a.slab_bytes_mut(src).unwrap().copy_from_slice(&[7_u8; 64]);
    let slabs_before = a.slabs().len();

    assert!(a.cow_clone_slab(exec, src, stream).is_err());
    assert_eq!(a.backend().copies(), 1);
    // The failed private copy is still live behind its release gate rather
    // than forgotten with a permanently pending ledger reservation.
    assert_eq!(a.slabs().len(), slabs_before + 1);
    assert_eq!(a.ledger().pending_release_buckets().cow_mutable_bytes, 64);

    a.events_mut().complete_all();
    assert_eq!(a.drain_release_queue().unwrap(), 1);
    assert_eq!(a.slabs().len(), slabs_before);
    assert_eq!(a.ledger().pending_release_buckets().cow_mutable_bytes, 0);
    assert!(a.slabs().get(src).is_ok());
}

// --- F10e: last_use prunes completed events ------------------------------------

#[test]
fn last_use_stays_bounded_by_pending_consumers() {
    let mut a = arena(1 << 20, CpuBackend::new());
    let exec = ExecId::new(1);
    let stream = StreamId::new(0);
    let slab = a.alloc_slab(exec, SlabRole::Transient, 8).unwrap();

    // 64 recorded uses, each completed immediately: `record_use` prunes the
    // proven-complete records on every call, so the vector cannot grow with
    // session length.
    for _ in 0..64 {
        let ev = a.record_use(slab, stream).unwrap();
        a.events_mut().complete(ev).unwrap();
    }
    let len = a.slabs().get(slab).unwrap().last_use.len();
    assert!(
        len <= 2,
        "last_use grew to {len} across 64 completed events"
    );

    // Only genuinely pending consumers accumulate.
    let _p1 = a.record_use(slab, stream).unwrap();
    assert_eq!(a.slabs().get(slab).unwrap().last_use.len(), 1);
    let _p2 = a.record_use(slab, stream).unwrap();
    assert_eq!(a.slabs().get(slab).unwrap().last_use.len(), 2);

    // Reclaim-side pruning: complete events drop before the all-complete check.
    let gate = a.release_slab(slab, stream).unwrap();
    a.events_mut().complete(gate).unwrap();
    assert!(!a.reclaim_ready(slab).unwrap()); // _p1/_p2 still pending
    a.events_mut().complete_all();
    assert!(a.reclaim_ready(slab).unwrap());
    assert_eq!(a.slabs().len(), 0);
}

// --- F10 drop-safety: final table drop enqueues slab, arena drains gated --------

#[test]
fn dropped_final_cow_table_enqueues_slab_for_event_gated_reclaim() {
    let mut a = arena(1 << 20, CpuBackend::new());
    let exec = ExecId::new(1);
    let queue = new_release_queue();
    a.attach_release_queue(queue.clone());

    let slab = a.alloc_slab(exec, SlabRole::CowMutable, 32).unwrap();
    let key = BlockKey("kv.layer0.k".into());
    let baseline = MemoryBuckets::zero();

    {
        let mut root = CowBlockTable::with_release_queue(queue.clone());
        root.insert_private(key.clone(), slab, DType::F16, 32)
            .unwrap();
        let child = root.fork_shared();
        drop(child); // 2 -> 1: non-final, must not enqueue
        assert!(queue.lock().unwrap().is_empty());
    } // drop root: 1 -> 0, the final reference enqueues the slab
    {
        let pending = queue.lock().unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0], slab);
    }

    // Drain begins release behind a fresh gate; bytes move to PendingRelease
    // but the slab is still live while the gate is in flight.
    assert_eq!(a.drain_release_queue().unwrap(), 0);
    assert!(a.slabs().get(slab).is_ok());
    assert_eq!(a.ledger().pending_release_buckets().cow_mutable_bytes, 32);
    assert!(queue.lock().unwrap().is_empty());

    // Gate completes -> the slab is reclaimed through the normal M4 path.
    a.events_mut().complete_all();
    assert_eq!(a.drain_release_queue().unwrap(), 1);
    assert!(a.slabs().get(slab).is_err());
    assert_eq!(a.slabs().len(), 0);
    a.ledger().assert_zero_leak(&baseline).unwrap();
}

#[test]
fn reclaim_ready_drains_queue_for_orphaned_slab() {
    // `Arena::reclaim_ready` itself must progress the queue (plan item 4):
    // calling it on the orphaned slab begins + eventually completes release.
    let mut a = arena(1 << 20, CpuBackend::new());
    let exec = ExecId::new(1);
    let queue = new_release_queue();
    a.attach_release_queue(queue.clone());
    let slab = a.alloc_slab(exec, SlabRole::CowMutable, 16).unwrap();

    let mut table = CowBlockTable::with_release_queue(queue.clone());
    table
        .insert_private(BlockKey("k".into()), slab, DType::F16, 16)
        .unwrap();
    drop(table);
    assert_eq!(queue.lock().unwrap().len(), 1);

    // First poll: drain began release (fresh gate pending) -> not yet free.
    assert!(!a.reclaim_ready(slab).unwrap());
    a.events_mut().complete_all();
    // Second poll: auto-release entry reclaims; subsequent polls then surface
    // the expired handle, so assert the pool state directly.
    a.drain_release_queue().unwrap();
    assert!(a.slabs().get(slab).is_err());
    a.ledger().assert_zero_leak(&MemoryBuckets::zero()).unwrap();
}
