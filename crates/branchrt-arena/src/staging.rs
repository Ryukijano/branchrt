//! Bounded page-locked host staging pool (Invariants H2, M1).
//!
//! Staging is explicit opt-in: callers pass [`TransferPolicy::AllowStagedCopy`]
//! and leases are accounted in the ledger's `host_pinned_staging_bytes`
//! bucket. `DeviceOnly` executions get [`BranchError::UnexpectedHostCopy`].

use branchrt_core::{BranchError, EventId, MemoryLedger, ReservationId, TransferPolicy};

use crate::backend::{Buffer, MemoryBackend};
use crate::event::{EventBackend, EventStatus};

/// One pinned staging lease.
#[derive(Debug)]
pub struct StagingLease {
    /// Byte length of the lease.
    pub bytes: usize,
    /// Ledger reservation charged for this lease (set by the arena).
    pub reservation: Option<ReservationId>,
    buffer: Buffer,
}

/// A staging release gated on a completion event (Invariant M4).
///
/// The lease stays charged in `used_bytes`/`live_leases` and its ledger
/// reservation stays in `PendingRelease` until the gate completes — mirroring
/// the slab `begin_release`/`reclaim` handshake so `cudaMemcpyAsync` host
/// staging cannot free buffers still in flight.
#[derive(Debug)]
struct PendingStagingRelease {
    gate: EventId,
    lease: StagingLease,
}

impl StagingLease {
    /// Shared byte view (valid on CPU/mock backends).
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        self.buffer.as_slice()
    }

    /// Mutable byte view (valid on CPU/mock backends).
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.buffer.as_mut_slice()
    }
}

/// Bounded pool of page-locked host staging buffers.
///
/// The pool itself only enforces `capacity_bytes`; ledger accounting happens
/// in [`crate::arena::Arena`] which owns the [`MemoryLedger`].
#[derive(Debug)]
pub struct PinnedStagingPool {
    capacity_bytes: usize,
    used_bytes: usize,
    live_leases: usize,
    /// Gated releases whose completion event has not yet reported complete.
    pending: Vec<PendingStagingRelease>,
}

impl PinnedStagingPool {
    /// Creates a pool capped at `capacity_bytes` (0 = staging disabled).
    #[must_use]
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_bytes,
            used_bytes: 0,
            live_leases: 0,
            pending: Vec::new(),
        }
    }

    /// Number of outstanding leases.
    #[must_use]
    pub const fn live_leases(&self) -> usize {
        self.live_leases
    }

    /// Configured cap.
    #[must_use]
    pub const fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    /// Currently leased bytes.
    #[must_use]
    pub const fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Checks policy and cap, then leases `bytes` of pinned memory.
    pub fn lease<B: MemoryBackend>(
        &mut self,
        backend: &mut B,
        policy: &TransferPolicy,
        op: &str,
        bytes: usize,
    ) -> Result<StagingLease, BranchError> {
        policy.check_host_copy(op, bytes as u64)?;
        let projected = self.used_bytes.saturating_add(bytes);
        if projected > self.capacity_bytes {
            return Err(BranchError::InsufficientMemoryBudget {
                required_bytes: projected as u64,
                available_bytes: self.capacity_bytes as u64,
                suggested_chunk: None,
                bucket: branchrt_core::MemoryBucket::HostPinnedStaging,
                unified_memory: false,
            });
        }
        let buffer = backend.alloc_host_pinned(bytes)?;
        self.used_bytes = projected;
        self.live_leases += 1;
        Ok(StagingLease {
            bytes,
            reservation: None,
            buffer,
        })
    }

    /// Returns a lease to the pool accounting (the buffer is freed via backend).
    pub fn release<B: MemoryBackend>(
        &mut self,
        backend: &mut B,
        lease: StagingLease,
    ) -> Result<(), BranchError> {
        self.used_bytes =
            self.used_bytes
                .checked_sub(lease.bytes)
                .ok_or_else(|| BranchError::InvalidConfig {
                    detail: "staging pool byte accounting underflow".into(),
                })?;
        self.live_leases = self.live_leases.saturating_sub(1);
        backend.free(lease.buffer)
    }

    /// Queues a staging release behind `gate` (Invariant M4).
    ///
    /// The lease stays charged in `used_bytes`/`live_leases` and its ledger
    /// reservation stays in `PendingRelease` until the event completes; nothing
    /// is freed here. The gate must be an event recorded after the lease's
    /// last stream use — the caller (`Arena::begin_release_staging`) records
    /// it on the issuing stream.
    pub fn begin_release(&mut self, gate: EventId, lease: StagingLease) {
        self.pending.push(PendingStagingRelease { gate, lease });
    }

    /// Number of gated releases still awaiting event completion.
    #[must_use]
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Reclaims every pending release whose gate reports complete.
    ///
    /// For each drained entry the ledger reservation is closed first
    /// (`mark_reclaimed`), then pool counters drop and the buffer returns to
    /// the backend — the same ordering `SlabPool::reclaim` uses. Returns the
    /// number of leases actually reclaimed.
    pub fn reclaim_ready<B: MemoryBackend, E: EventBackend>(
        &mut self,
        backend: &mut B,
        events: &E,
        ledger: &mut MemoryLedger,
    ) -> Result<usize, BranchError> {
        let mut reclaimed = 0;
        let mut i = 0;
        while i < self.pending.len() {
            let (gate, resv) = (self.pending[i].gate, self.pending[i].lease.reservation);
            if events.poll(gate)? != EventStatus::Complete {
                i += 1;
                continue;
            }
            let entry = self.pending.remove(i);
            if let Some(resv) = resv {
                ledger.mark_reclaimed(resv, gate)?;
            }
            self.release(backend, entry.lease)?;
            reclaimed += 1;
        }
        Ok(reclaimed)
    }

    /// Sanity check used by zero-leak assertions.
    #[must_use]
    pub fn is_drained(&self) -> bool {
        self.used_bytes == 0
    }
}
