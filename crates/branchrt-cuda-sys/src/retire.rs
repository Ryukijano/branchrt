//! Stream-ordered retirement ring buffer (`(AllocationId, Vec<CudaEvent>, Resource)`).
//!
//! Resources enter the ring when released while GPU work may still be in flight
//! and are dropped ONLY after every gating [`CudaEvent`] reports
//! [`EventStatus::Complete`].

use std::collections::VecDeque;

use crate::error::CudaError;
use crate::stream::{CudaEvent, EventStatus};

/// Strongly typed unique identifier for a device allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AllocationId(pub u64);

/// One entry waiting on one or more CUDA completion events before destruction.
struct PendingEntry<T> {
    id: AllocationId,
    events: Vec<CudaEvent>,
    resource: Option<T>,
}

/// Rejected retirement push that preserves complete ownership of the resource.
///
/// This type prevents the fail-open failure mode where a full ring indirectly
/// drops device memory while consumer kernels may still be in flight.
pub struct RetirementPushError<T> {
    error: CudaError,
    events: Vec<CudaEvent>,
    resource: T,
}

impl<T> RetirementPushError<T> {
    /// Original ring/polling error.
    #[must_use]
    pub const fn error(&self) -> &CudaError {
        &self.error
    }

    /// Returns `(error, events, resource)` so callers can retry or use a safe fallback.
    #[must_use]
    pub fn into_parts(self) -> (CudaError, Vec<CudaEvent>, T) {
        (self.error, self.events, self.resource)
    }
}

impl<T> std::fmt::Debug for RetirementPushError<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RetirementPushError")
            .field("error", &self.error)
            .field("events", &self.events.len())
            .finish_non_exhaustive()
    }
}

/// Bounded ring buffer enforcing event-ordered resource reclamation.
pub struct RetirementRing<T> {
    capacity: usize,
    entries: VecDeque<PendingEntry<T>>,
    reclaimed_count: u64,
    drop_synced_count: u64,
}

impl<T> RetirementRing<T> {
    /// Creates a bounded ring buffer. Rejects `capacity == 0`.
    pub fn new(capacity: usize) -> Result<Self, CudaError> {
        if capacity == 0 {
            return Err(CudaError::InvalidArg {
                detail: "retirement ring capacity must be > 0".into(),
            });
        }
        Ok(Self {
            capacity,
            entries: VecDeque::with_capacity(capacity),
            reclaimed_count: 0,
            drop_synced_count: 0,
        })
    }

    /// Ring capacity.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of allocations still awaiting event completion.
    #[must_use]
    pub fn pending_len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when nothing is awaiting reclamation.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total resources reclaimed via [`Self::poll_reclaim`] or [`Self::drain_blocking`].
    #[must_use]
    pub const fn reclaimed_count(&self) -> u64 {
        self.reclaimed_count
    }

    /// Total entries synchronized inside `Drop` as a fail-safe against use-after-free.
    #[must_use]
    pub const fn drop_synced_count(&self) -> u64 {
        self.drop_synced_count
    }

    /// Enqueues `(id, event, resource)` for event-gated reclamation.
    ///
    /// Attempts a non-blocking poll first if the ring is full; returns
    /// [`CudaError::RetirementRingFull`] if still at capacity (caller must
    /// keep backpressure rather than silently freeing in-flight memory).
    pub fn push(
        &mut self,
        id: AllocationId,
        event: CudaEvent,
        resource: T,
    ) -> Result<(), RetirementPushError<T>> {
        self.push_multi(id, vec![event], resource)
    }

    /// Enqueues a resource gated on multiple consumer stream completion events.
    ///
    /// On ring-full backpressure, returns the rejected `(error, events, resource)`
    /// untouched so callers (such as `Drop` handlers) can fall back to
    /// synchronizing before freeing instead of losing ownership or freeing early.
    pub fn try_push_multi(
        &mut self,
        id: AllocationId,
        events: Vec<CudaEvent>,
        resource: T,
    ) -> Result<(), RetirementPushError<T>> {
        if self.entries.len() >= self.capacity {
            if let Err(error) = self.poll_reclaim() {
                return Err(RetirementPushError {
                    error,
                    events,
                    resource,
                });
            }
        }
        if self.entries.len() >= self.capacity {
            return Err(RetirementPushError {
                error: CudaError::RetirementRingFull {
                    capacity: self.capacity,
                },
                events,
                resource,
            });
        }
        self.entries.push_back(PendingEntry {
            id,
            events,
            resource: Some(resource),
        });
        Ok(())
    }

    /// Enqueues a resource gated on multiple consumer stream completion events.
    pub fn push_multi(
        &mut self,
        id: AllocationId,
        events: Vec<CudaEvent>,
        resource: T,
    ) -> Result<(), RetirementPushError<T>> {
        self.try_push_multi(id, events, resource)
    }

    /// Polls every pending entry with `cudaEventQuery` and drops those whose
    /// gating events have all completed.
    ///
    /// Multi-stream safe: a slow event on stream A does not prevent reclaiming
    /// a completed entry from stream B.
    pub fn poll_reclaim(&mut self) -> Result<Vec<AllocationId>, CudaError> {
        let mut reclaimed_ids = Vec::new();
        let len = self.entries.len();
        for _ in 0..len {
            let Some(mut entry) = self.entries.pop_front() else {
                break;
            };
            let mut still_pending = Vec::new();
            let mut query_err = None;
            for ev in entry.events.drain(..) {
                match ev.query() {
                    Ok(EventStatus::Complete) => {}
                    Ok(EventStatus::Pending) => still_pending.push(ev),
                    Err(e) => {
                        still_pending.push(ev);
                        if query_err.is_none() {
                            query_err = Some(e);
                        }
                    }
                }
            }
            if still_pending.is_empty() {
                drop(entry.resource.take());
                self.reclaimed_count += 1;
                reclaimed_ids.push(entry.id);
            } else {
                entry.events = still_pending;
                self.entries.push_back(entry);
            }
            if let Some(err) = query_err {
                return Err(err);
            }
        }
        Ok(reclaimed_ids)
    }

    /// Blocks until every pending entry completes and drops them all.
    pub fn drain_blocking(&mut self) -> Result<usize, CudaError> {
        let mut count = 0_usize;
        while let Some(mut entry) = self.entries.pop_front() {
            for ev in &entry.events {
                ev.synchronize()?;
            }
            drop(entry.resource.take());
            self.reclaimed_count += 1;
            count += 1;
        }
        Ok(count)
    }
}

impl<T> Drop for RetirementRing<T> {
    fn drop(&mut self) {
        // Fail-safe: never drop resources while GPU events may still be pending.
        while let Some(mut entry) = self.entries.pop_front() {
            for ev in &entry.events {
                let _ = ev.synchronize();
            }
            self.drop_synced_count += 1;
            drop(entry.resource.take());
        }
    }
}
