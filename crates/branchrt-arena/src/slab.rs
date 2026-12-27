//! Device slab pool with stream-ordered deferred reclamation (C2, C3, C4).
//!
//! Slabs are backend-owned buffers sub-allocated by the arena. A slab carries:
//! - `is_frozen`: immutable shared prefix flag (Invariant C2),
//! - `last_use`: `(StreamId, EventId)` records of in-flight consumers (C3),
//! - `reservation`: the [`MemoryLedger`] admission record (M1/M2),
//! - `release_event`: the event chosen to gate reclamation at release time.
//!
//! `SlabPool::reclaim` frees the backend buffer only after every recorded
//! event (uses plus the release gate) reports complete — never at `Drop` time
//! while work may be in flight.

use branchrt_core::{BranchError, EventId, MemoryLedger, ReservationId, SlabId, StreamId};

use crate::backend::{Buffer, MemoryBackend};
use crate::event::{all_complete, EventBackend, EventStatus};
use crate::handle::{ArenaHandle, HandleKind, HandleTable};

/// Role a slab plays in ledger accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlabRole {
    /// Frozen shared prefix (ImmutablePrefix bucket).
    ImmutablePrefix,
    /// Per-branch mutable state (CowMutable bucket).
    CowMutable,
    /// Scratch/workspace (TransientWorkspace bucket).
    Transient,
}

/// One arena slab.
#[derive(Debug)]
pub struct Slab {
    /// Slab id inside the arena.
    pub id: SlabId,
    /// Accounting role.
    pub role: SlabRole,
    /// Invariant C2: frozen slabs expose read views only; mutation forces CoW.
    pub is_frozen: bool,
    /// In-flight consumer events gating reclamation (Invariant C3).
    pub last_use: Vec<(StreamId, EventId)>,
    /// Event chosen by `begin_release` to gate ledger reclamation.
    pub release_event: Option<EventId>,
    /// Ledger reservation backing this slab's bytes.
    pub reservation: ReservationId,
    /// Backend-owned storage.
    pub buffer: Buffer,
}

impl Slab {
    /// Slab size in bytes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.buffer.bytes
    }

    /// Records a consumer event that must complete before reclamation.
    pub fn record_use(&mut self, stream: StreamId, event: EventId) {
        self.last_use.push((stream, event));
    }
}

/// Pool of live slabs issuing generational handles.
#[derive(Debug)]
pub struct SlabPool {
    slabs: HandleTable<Slab>,
    next_id: u64,
}

impl Default for SlabPool {
    fn default() -> Self {
        Self::new()
    }
}

impl SlabPool {
    /// Creates an empty pool.
    #[must_use]
    pub fn new() -> Self {
        Self {
            slabs: HandleTable::new(HandleKind::Slab),
            next_id: 1,
        }
    }

    /// Allocates the next [`SlabId`].
    pub fn next_slab_id(&mut self) -> SlabId {
        let id = SlabId::new(self.next_id);
        self.next_id += 1;
        id
    }

    /// Registers a slab, returning its generational handle.
    pub fn insert(&mut self, slab: Slab) -> ArenaHandle {
        self.slabs.insert(slab)
    }

    /// Shared access via generational handle.
    pub fn get(&self, handle: ArenaHandle) -> Result<&Slab, BranchError> {
        self.slabs.get(handle)
    }

    /// Mutable access via generational handle.
    pub fn get_mut(&mut self, handle: ArenaHandle) -> Result<&mut Slab, BranchError> {
        self.slabs.get_mut(handle)
    }

    /// Number of live slabs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slabs.len()
    }

    /// Returns `true` when no slabs are live.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slabs.is_empty()
    }

    /// Begins stream-ordered release: moves the ledger reservation to
    /// `PendingRelease` behind `gate_event` and stamps it on the slab.
    pub fn begin_release(
        &mut self,
        handle: ArenaHandle,
        gate_event: EventId,
        ledger: &mut MemoryLedger,
    ) -> Result<(), BranchError> {
        let slab = self.slabs.get_mut(handle)?;
        if slab.release_event.is_some() {
            return Err(BranchError::InvalidConfig {
                detail: format!("slab {} release already begun", slab.id),
            });
        }
        ledger.begin_release(slab.reservation, gate_event)?;
        slab.release_event = Some(gate_event);
        Ok(())
    }

    /// Attempts reclamation of `handle`.
    ///
    /// Returns `Ok(false)` while the release gate or any recorded consumer
    /// event is pending. On success the ledger reservation is closed and the
    /// buffer is returned to the backend (Invariants C3/M4).
    pub fn reclaim<B, E>(
        &mut self,
        handle: ArenaHandle,
        backend: &mut B,
        events: &E,
        ledger: &mut MemoryLedger,
    ) -> Result<bool, BranchError>
    where
        B: MemoryBackend,
        E: EventBackend,
    {
        let (last_use_empty_complete, gate) = {
            let slab = self.slabs.get(handle)?;
            let gate = slab.release_event.ok_or(BranchError::InvalidConfig {
                detail: format!("slab {} has no pending release", slab.id),
            })?;
            if events.poll(gate)? != EventStatus::Complete {
                return Ok(false);
            }
            (all_complete(events, &slab.last_use)?, gate)
        };
        if !last_use_empty_complete {
            return Ok(false);
        }
        let slab = self.slabs.remove(handle)?;
        ledger.mark_reclaimed(slab.reservation, gate)?;
        backend.free(slab.buffer)?;
        Ok(true)
    }
}
