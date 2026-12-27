//! Top-level arena façade: ledger + slab pool + staging + events.

use branchrt_core::{
    BranchError, EventId, ExecId, MemoryBuckets, MemoryLedger, MemoryLedgerConfig, StreamId,
    TransferPolicy,
};

use crate::backend::MemoryBackend;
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
    pub fn cow_clone_slab(
        &mut self,
        exec_id: ExecId,
        src: ArenaHandle,
    ) -> Result<ArenaHandle, BranchError> {
        let src_bytes = self.slabs.get(src)?.buffer.as_slice().to_vec();
        let dst = self.alloc_slab(exec_id, SlabRole::CowMutable, src_bytes.len())?;
        self.slabs
            .get_mut(dst)?
            .buffer
            .as_mut_slice()
            .copy_from_slice(&src_bytes);
        Ok(dst)
    }

    /// Records `stream` consumption of `slab`; returns the recorded event.
    pub fn record_use(
        &mut self,
        slab: ArenaHandle,
        stream: StreamId,
    ) -> Result<EventId, BranchError> {
        let ev = self.events.record(stream);
        self.slabs.get_mut(slab)?.record_use(stream, ev);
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
    /// Returns `Ok(false)` while any gating event is still pending.
    pub fn reclaim_ready(&mut self, slab: ArenaHandle) -> Result<bool, BranchError> {
        self.slabs
            .reclaim(slab, &mut self.backend, &self.events, &mut self.ledger)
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

    /// Returns a staging lease and closes its ledger reservation.
    ///
    /// Host staging in this slice is used synchronously, so release is
    /// immediate: the reservation is moved through `PendingRelease` behind a
    /// freshly recorded event and reclaimed in the same call (M4 ordering is
    /// still exercised through the ledger handshake).
    pub fn release_staging(
        &mut self,
        stream: StreamId,
        lease: StagingLease,
    ) -> Result<(), BranchError> {
        if let Some(resv) = lease.reservation {
            let gate = self.events.record(stream);
            self.ledger.begin_release(resv, gate)?;
            self.staging.release(&mut self.backend, lease)?;
            self.ledger.mark_reclaimed(resv, gate)?;
        } else {
            self.staging.release(&mut self.backend, lease)?;
        }
        Ok(())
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
