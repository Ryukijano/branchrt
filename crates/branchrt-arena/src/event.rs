//! Completion events gating stream-ordered reclamation (Invariants C3, M4).
//!
//! A slab (or ledger reservation) records the events of every stream that last
//! consumed it. Bytes may return to the free list only after all of them
//! report [`EventStatus::Complete`]. The CPU/mock backend implements events as
//! manually completed tokens so tests exercise ordering without CUDA.

use std::collections::BTreeMap;

use branchrt_core::{BranchError, EventId, StreamId};

/// Poll state of a recorded completion event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventStatus {
    /// Still in flight; dependents must wait.
    Pending,
    /// Finished; gated resources may be reclaimed.
    Complete,
}

/// Backend-agnostic completion-event interface.
pub trait EventBackend {
    /// Records an event on `stream` and returns its id.
    fn record(&mut self, stream: StreamId) -> EventId;
    /// Queries whether `event` has completed.
    fn poll(&self, event: EventId) -> Result<EventStatus, BranchError>;
    /// Blocks (or spins) until `event` completes; backends may no-op when the
    /// caller guarantees completion by construction.
    fn synchronize(&self, event: EventId) -> Result<(), BranchError>;
}

/// Deterministic event backend for tests and CPU execution.
///
/// Events stay [`EventStatus::Pending`] until [`Self::complete`] is called,
/// letting tests prove that reclamation is strictly event-ordered.
#[derive(Debug, Default)]
pub struct MockEventBackend {
    next: u64,
    events: BTreeMap<EventId, (StreamId, EventStatus)>,
}

impl MockEventBackend {
    /// Creates an empty mock backend.
    #[must_use]
    pub fn new() -> Self {
        Self {
            next: 1,
            events: BTreeMap::new(),
        }
    }

    /// Marks `event` complete (test hook standing in for `cudaEventQuery`).
    pub fn complete(&mut self, event: EventId) -> Result<(), BranchError> {
        match self.events.get_mut(&event) {
            Some((_, status)) => {
                *status = EventStatus::Complete;
                Ok(())
            }
            None => Err(BranchError::InvalidConfig {
                detail: format!("unknown event {event}"),
            }),
        }
    }

    /// Marks every pending event complete.
    pub fn complete_all(&mut self) {
        for (_, status) in self.events.values_mut() {
            *status = EventStatus::Complete;
        }
    }
}

impl EventBackend for MockEventBackend {
    fn record(&mut self, stream: StreamId) -> EventId {
        let id = EventId::new(self.next);
        self.next += 1;
        self.events.insert(id, (stream, EventStatus::Pending));
        id
    }

    fn poll(&self, event: EventId) -> Result<EventStatus, BranchError> {
        self.events
            .get(&event)
            .map(|(_, s)| *s)
            .ok_or(BranchError::InvalidConfig {
                detail: format!("unknown event {event}"),
            })
    }

    fn synchronize(&self, event: EventId) -> Result<(), BranchError> {
        match self.poll(event)? {
            EventStatus::Complete => Ok(()),
            EventStatus::Pending => Err(BranchError::InvalidConfig {
                detail: format!("mock event {event} still pending; call complete()"),
            }),
        }
    }
}

/// Polls a set of `(stream, event)` last-use records; `true` iff all complete.
pub fn all_complete<B: EventBackend>(
    backend: &B,
    last_use: &[(StreamId, EventId)],
) -> Result<bool, BranchError> {
    for (_, event) in last_use {
        if backend.poll(*event)? != EventStatus::Complete {
            return Ok(false);
        }
    }
    Ok(true)
}
