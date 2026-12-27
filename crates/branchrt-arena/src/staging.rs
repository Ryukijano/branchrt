//! Bounded page-locked host staging pool (Invariants H2, M1).
//!
//! Staging is explicit opt-in: callers pass [`TransferPolicy::AllowStagedCopy`]
//! and leases are accounted in the ledger's `host_pinned_staging_bytes`
//! bucket. `DeviceOnly` executions get [`BranchError::UnexpectedHostCopy`].

use branchrt_core::{BranchError, ReservationId, TransferPolicy};

use crate::backend::{Buffer, MemoryBackend};

/// One pinned staging lease.
#[derive(Debug)]
pub struct StagingLease {
    /// Byte length of the lease.
    pub bytes: usize,
    /// Ledger reservation charged for this lease (set by the arena).
    pub reservation: Option<ReservationId>,
    buffer: Buffer,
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
}

impl PinnedStagingPool {
    /// Creates a pool capped at `capacity_bytes` (0 = staging disabled).
    #[must_use]
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_bytes,
            used_bytes: 0,
            live_leases: 0,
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

    /// Sanity check used by zero-leak assertions.
    #[must_use]
    pub fn is_drained(&self) -> bool {
        self.used_bytes == 0
    }
}
