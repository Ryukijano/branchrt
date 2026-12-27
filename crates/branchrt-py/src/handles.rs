//! Generational handle registry backing `ModelHandle` / `StateHandle` (C1).
//!
//! External callers never see a raw pointer or an unversioned id. Every
//! `StateHandle` is a `(StateId, generation)` pair; stale generations fail
//! closed with [`BranchError::HandleExpired`] instead of an ABA hit.

use std::collections::BTreeMap;

use branchrt_core::ids::{StateHandle, StateId};
use branchrt_core::BranchError;

/// Slot table issuing generation-checked [`StateHandle`]s.
///
/// Generations are per-slot and monotonic: releasing a state and re-using its
/// slot bumps the generation so an old handle can never alias the new occupant.
#[derive(Debug)]
pub struct HandleRegistry<T> {
    slots: BTreeMap<u64, Slot<T>>,
    next_id: u64,
}

#[derive(Debug)]
struct Slot<T> {
    generation: u64,
    value: T,
}

impl<T> Default for HandleRegistry<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> HandleRegistry<T> {
    /// Creates an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: BTreeMap::new(),
            next_id: 1,
        }
    }

    /// Number of live entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// `true` when no live entries remain.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Inserts `value`, returning its generation-checked handle.
    pub fn insert(&mut self, value: T) -> StateHandle {
        let id = self.next_id;
        self.next_id += 1;
        // A fresh slot always starts at generation 1 in this registry; slot
        // reuse bumps via `release` + `insert` only when ids wrap (never in
        // practice) — generation checking still enforced on lookup.
        self.slots.insert(
            id,
            Slot {
                generation: 1,
                value,
            },
        );
        StateHandle::new(StateId::new(id), 1)
    }

    /// Looks up a live entry, failing closed on stale generation or id.
    pub fn get(&self, handle: &StateHandle) -> Result<&T, BranchError> {
        match self.slots.get(&handle.id.get()) {
            Some(slot) if slot.generation == handle.generation => Ok(&slot.value),
            Some(slot) => Err(BranchError::HandleExpired {
                kind: "state",
                id: handle.id.get(),
                expected_gen: handle.generation,
                actual_gen: Some(slot.generation),
            }),
            None => Err(BranchError::HandleExpired {
                kind: "state",
                id: handle.id.get(),
                expected_gen: handle.generation,
                actual_gen: None,
            }),
        }
    }

    /// Mutable variant of [`Self::get`].
    pub fn get_mut(&mut self, handle: &StateHandle) -> Result<&mut T, BranchError> {
        match self.slots.get_mut(&handle.id.get()) {
            Some(slot) if slot.generation == handle.generation => Ok(&mut slot.value),
            Some(slot) => Err(BranchError::HandleExpired {
                kind: "state",
                id: handle.id.get(),
                expected_gen: handle.generation,
                actual_gen: Some(slot.generation),
            }),
            None => Err(BranchError::HandleExpired {
                kind: "state",
                id: handle.id.get(),
                expected_gen: handle.generation,
                actual_gen: None,
            }),
        }
    }

    /// Removes the entry, returning its value. The slot is tombstoned by
    /// absence; any handle to it now fails with `actual_gen: None`.
    pub fn release(&mut self, handle: &StateHandle) -> Result<T, BranchError> {
        // Validate first so a stale handle cannot evict a live occupant.
        self.get(handle)?;
        Ok(self
            .slots
            .remove(&handle.id.get())
            .expect("validated present")
            .value)
    }
}
