//! Top-level arena façade: ledger + slab pool + staging + events.

use branchrt_core::{
    BranchError, EventId, ExecId, MemoryBuckets, MemoryLedger, MemoryLedgerConfig, StreamId,
    TransferPolicy,
};

use crate::backend::MemoryBackend;
use crate::cow::SlabReleaseQueue;
use crate::event::EventBackend;
use crate::handle::ArenaHandle;
use crate::prefix::PrefixHandle;
use crate::slab::{Slab, SlabPool, SlabRole};
use crate::staging::{PinnedStagingPool, StagingLease};

/// Static arena configuration.
#[derive(Debug, Clone)]
pub struct ArenaConfig {
    /// Ledger budget/admission rules.
    pub ledger: MemoryLedgerConfig,
    /// Hard cap for page-locked staging pool bytes.
    pub staging_capacity_bytes: usize,
}

/// Unified arena over a memory backend and event backend.
///
/// All slab bytes are admitted through the [`MemoryLedger`] before
/// allocation; release is a two-phase event-ordered handshake
/// (`release_slab` → `reclaim_ready`).
pub struct Arena<B, E> {
    backend: B,
    events: E,
    ledger: MemoryLedger,
    slabs: SlabPool,
    staging: PinnedStagingPool,
    /// Optional sink fed by dropped `CowBlockTable`s (F10 drop-safety).
    release_queue: Option<SlabReleaseQueue>,
    /// Slabs whose release was begun by queue drain and still await completion.
    auto_release: Vec<ArenaHandle>,
}

impl<B: MemoryBackend, E: EventBackend> Arena<B, E> {
    /// Creates an arena over `backend`/`events` honoring `config`.
    #[must_use]
    pub fn new(backend: B, events: E, config: ArenaConfig) -> Self {
        Self {
            backend,
            events,
            ledger: MemoryLedger::new(config.ledger),
            slabs: SlabPool::new(),
            staging: PinnedStagingPool::new(config.staging_capacity_bytes),
            release_queue: None,
            auto_release: Vec::new(),
        }
    }

    /// Ledger view for admission checks and leak assertions.
    #[must_use]
    pub const fn ledger(&self) -> &MemoryLedger {
        &self.ledger
    }

    /// Slab pool.
    #[must_use]
    pub const fn slabs(&self) -> &SlabPool {
        &self.slabs
    }

    /// Mutable slab pool access (e.g., CoW bookkeeping).
    pub fn slabs_mut(&mut self) -> &mut SlabPool {
        &mut self.slabs
    }

    /// Event backend (e.g., to complete mock events in tests).
    #[must_use]
    pub const fn events(&self) -> &E {
        &self.events
    }

    /// Mutable event backend access.
    pub fn events_mut(&mut self) -> &mut E {
        &mut self.events
    }

    /// Staging pool view.
    #[must_use]
    pub const fn staging(&self) -> &PinnedStagingPool {
        &self.staging
    }

    /// Backend view (e.g., to assert copy dispatch in tests).
    #[must_use]
    pub const fn backend(&self) -> &B {
        &self.backend
    }

    /// Mutable backend access.
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Attaches the shared queue that dropped `CowBlockTable`s report their
    /// final slabs to. Drained in [`Self::reclaim_ready`] and by the explicit
    /// [`Self::drain_release_queue`].
    pub fn attach_release_queue(&mut self, queue: SlabReleaseQueue) {
        self.release_queue = Some(queue);
    }

    /// Allocates a slab: ledger admission first (M2), then backend alloc.
    ///
    /// `role` selects the ledger bucket; `exec_id` owns the reservation.
    pub fn alloc_slab(
        &mut self,
        exec_id: ExecId,
        role: SlabRole,
        bytes: usize,
    ) -> Result<ArenaHandle, BranchError> {
        let mut buckets = MemoryBuckets::zero();
        match role {
            SlabRole::ImmutablePrefix => buckets.immutable_prefix_bytes = bytes as u64,
            SlabRole::CowMutable => buckets.cow_mutable_bytes = bytes as u64,
            SlabRole::Transient => buckets.transient_workspace_bytes = bytes as u64,
        }
        self.ledger.check_admission(&buckets, None, None)?;
        let buffer = self.backend.alloc_device(bytes)?;
        let slab_id = self.slabs.next_slab_id();
        let reservation = self
            .ledger
            .reserve(exec_id, Some(slab_id), buckets, None, None)?;
        Ok(self.slabs.insert(Slab {
            id: slab_id,
            role,
            is_frozen: false,
            last_use: Vec::new(),
            release_event: None,
            reservation,
            buffer,
        }))
    }

    /// Freezes a slab into a shared read-only prefix (C2).
    pub fn freeze_prefix(&mut self, slab: ArenaHandle) -> Result<PrefixHandle, BranchError> {
        PrefixHandle::freeze(&mut self.slabs, slab)
    }

    /// Allocates a private copy of `src` for CoW (caller writes into it).
    ///
    /// The bytes move through [`MemoryBackend::copy_device_to_device`] —
    /// stream-ordered on `stream`, never through the host (Invariant H1). One
    /// completion event is recorded on the stream after the copy and stamped
    /// on both slabs' `last_use`, so neither may be reclaimed while the copy
    /// is potentially in flight (Invariant C3).
    pub fn cow_clone_slab(
        &mut self,
        exec_id: ExecId,
        src: ArenaHandle,
        stream: StreamId,
    ) -> Result<ArenaHandle, BranchError> {
        let src_bytes = self.slabs.get(src)?.bytes();
        let dst = self.alloc_slab(exec_id, SlabRole::CowMutable, src_bytes)?;
        let copy = {
            let (src_slab, dst_slab) = self.slabs.get2_mut(src, dst)?;
            self.backend
                .copy_device_to_device(&src_slab.buffer, &mut dst_slab.buffer, stream)
        };
        if let Err(e) = copy {
            // Orphaned private slab: begin stream-ordered release and track it
            // in the arena-owned auto-release set. Without this tracking the
            // handle would be forgotten here and the slab could never be
            // reclaimed even though its ledger reservation was pending.
            if self.release_slab(dst, stream).is_ok() {
                self.auto_release.push(dst);
            }
            return Err(e);
        }
        let ev = self.events.record(stream);
        self.slabs
            .get_mut(dst)?
            .record_use(stream, ev, &self.events)?;
        self.slabs
            .get_mut(src)?
            .record_use(stream, ev, &self.events)?;
        Ok(dst)
    }

    /// Records `stream` consumption of `slab`; returns the recorded event.
    ///
    /// `Slab::record_use` prunes completed entries first, keeping `last_use`
    /// bounded by in-flight consumers only (audit F10e).
    pub fn record_use(
        &mut self,
        slab: ArenaHandle,
        stream: StreamId,
    ) -> Result<EventId, BranchError> {
        let ev = self.events.record(stream);
        self.slabs
            .get_mut(slab)?
            .record_use(stream, ev, &self.events)?;
        Ok(ev)
    }

    /// Begins deferred release: reservation moves to `PendingRelease` behind a
    /// fresh event recorded on `stream` (C3/M4).
    pub fn release_slab(
        &mut self,
        slab: ArenaHandle,
        stream: StreamId,
    ) -> Result<EventId, BranchError> {
        let gate = self.events.record(stream);
        self.slabs.begin_release(slab, gate, &mut self.ledger)?;
        Ok(gate)
    }

    /// Attempts reclamation of a slab whose release was begun.
    ///
    /// Returns `Ok(false)` while any gating event is still pending. Also drains
    /// the attached release queue (slabs orphaned by dropped `CowBlockTable`s)
    /// so every poll pass progresses the whole pending set.
    pub fn reclaim_ready(&mut self, slab: ArenaHandle) -> Result<bool, BranchError> {
        // Drain first: an orphaned handle has no release_event until the queue
        // is processed, and every poll pass should progress the pending set.
        self.drain_release_queue()?;
        self.slabs
            .reclaim(slab, &mut self.backend, &self.events, &mut self.ledger)
    }

    /// Drains the attached release queue: begins stream-ordered release for
    /// each newly orphaned slab and reclaims everything whose gate completed.
    ///
    /// The gate for each slab is recorded on its most recent consumer stream
    /// (falling back to stream 0) so reclamation orders after its last use.
    /// Returns the number of slabs actually reclaimed in this call.
    pub fn drain_release_queue(&mut self) -> Result<usize, BranchError> {
        if let Some(queue) = &self.release_queue {
            let incoming: Vec<ArenaHandle> = queue
                .lock()
                .map(|mut pending| pending.drain(..).collect())
                .unwrap_or_default();
            for handle in incoming {
                let Ok(slab) = self.slabs.get(handle) else {
                    continue; // already reclaimed elsewhere or forged handle
                };
                if slab.release_event.is_some() {
                    continue; // release already begun explicitly
                }
                let stream = slab
                    .last_use
                    .last()
                    .map(|(s, _)| *s)
                    .unwrap_or_else(|| StreamId::new(0));
                let gate = self.events.record(stream);
                self.slabs.begin_release(handle, gate, &mut self.ledger)?;
                self.auto_release.push(handle);
            }
        }
        let mut reclaimed = 0;
        let mut keep = Vec::with_capacity(self.auto_release.len());
        for handle in std::mem::take(&mut self.auto_release) {
            match self
                .slabs
                .reclaim(handle, &mut self.backend, &self.events, &mut self.ledger)
            {
                Ok(true) => reclaimed += 1,
                Ok(false) => keep.push(handle),
                Err(_) => {} // expired or released elsewhere; drop from tracking
            }
        }
        self.auto_release = keep;
        Ok(reclaimed)
    }

    /// Leases pinned staging under an explicit policy (H2).
    pub fn lease_staging(
        &mut self,
        policy: &TransferPolicy,
        op: &str,
        exec_id: ExecId,
        bytes: usize,
    ) -> Result<StagingLease, BranchError> {
        let mut buckets = MemoryBuckets::zero();
        buckets.host_pinned_staging_bytes = bytes as u64;
        self.ledger.check_admission(&buckets, None, None)?;
        let mut lease = self.staging.lease(&mut self.backend, policy, op, bytes)?;
        let resv = self.ledger.reserve(exec_id, None, buckets, None, None)?;
        lease.reservation = Some(resv);
        Ok(lease)
    }

    /// Begins stream-ordered release of a staging lease (M4 async half).
    ///
    /// Records a gate event on `stream`, moves the lease's ledger reservation
    /// to `PendingRelease`, and parks the lease in the staging pool's pending
    /// queue. **Nothing is freed here**: bytes stay charged until
    /// [`Self::reclaim_staging_ready`] observes the gate complete — the safe
    /// shape for `cudaMemcpyAsync` staging whose device use may outlive the
    /// host call. Returns the gate event.
    pub fn begin_release_staging(
        &mut self,
        stream: StreamId,
        lease: StagingLease,
    ) -> Result<EventId, BranchError> {
        let gate = self.events.record(stream);
        if let Some(resv) = lease.reservation {
            self.ledger.begin_release(resv, gate)?;
        }
        self.staging.begin_release(gate, lease);
        Ok(gate)
    }

    /// Reclaims every pending staging release whose gate completed.
    ///
    /// Returns the number of leases actually drained. A pending gate leaves
    /// `used_bytes`/`live_leases` and the `PendingRelease` bucket untouched.
    pub fn reclaim_staging_ready(&mut self) -> Result<usize, BranchError> {
        self.staging
            .reclaim_ready(&mut self.backend, &self.events, &mut self.ledger)
    }

    /// Begins stream-ordered release of a staging lease.
    ///
    /// This is the safe release entry point for both synchronous CPU/mock use
    /// and asynchronous device copies: it never frees the buffer inline. The
    /// lease is moved behind a stream completion event and remains charged in
    /// staging/ledger accounting until [`Self::reclaim_staging_ready`] observes
    /// that event complete. Returns the gate event.
    pub fn release_staging(
        &mut self,
        stream: StreamId,
        lease: StagingLease,
    ) -> Result<EventId, BranchError> {
        self.begin_release_staging(stream, lease)
    }

    /// Mutable slab access for writes (rejects frozen slabs — C2).
    pub fn slab_bytes_mut(&mut self, slab: ArenaHandle) -> Result<&mut [u8], BranchError> {
        let s = self.slabs.get_mut(slab)?;
        if s.is_frozen {
            return Err(BranchError::InvalidConfig {
                detail: "frozen slab rejects writes; CoW first".into(),
            });
        }
        Ok(s.buffer.as_mut_slice())
    }

    /// Shared slab bytes.
    pub fn slab_bytes(&self, slab: ArenaHandle) -> Result<&[u8], BranchError> {
        Ok(self.slabs.get(slab)?.buffer.as_slice())
    }
}
