//! Generational handle table (Invariant C1).
//!
//! External callers never see raw pointers or slot indices without a
//! generation. Stale handles fail closed with [`BranchError::HandleExpired`].

use branchrt_core::BranchError;

/// Discriminates handle classes in error messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HandleKind {
    /// Arena slab handle.
    Slab,
    /// Immutable prefix handle.
    Prefix,
    /// Ring buffer handle.
    Ring,
    /// CoW block-table handle.
    CowTable,
    /// Pinned staging lease handle.
    Staging,
}

impl HandleKind {
    /// Canonical label used in [`BranchError::HandleExpired`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Slab => "slab",
            Self::Prefix => "prefix",
            Self::Ring => "ring",
            Self::CowTable => "cow_table",
            Self::Staging => "staging",
        }
    }
}

/// Generation-checked arena handle (slot + generation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ArenaHandle {
    /// Slot index in the owning [`HandleTable`].
    pub slot: u32,
    /// Generation captured at allocation time.
    pub generation: u64,
    /// Handle class.
    pub kind: HandleKind,
}

#[derive(Debug)]
struct Slot<T> {
    generation: u64,
    value: Option<T>,
}

/// Typed slot map issuing [`ArenaHandle`]s with ABA-safe generations.
#[derive(Debug)]
pub struct HandleTable<T> {
    kind: HandleKind,
    slots: Vec<Slot<T>>,
    free: Vec<u32>,
    live: usize,
}

impl<T> HandleTable<T> {
    /// Creates an empty table for `kind`.
    #[must_use]
    pub fn new(kind: HandleKind) -> Self {
        Self {
            kind,
            slots: Vec::new(),
            free: Vec::new(),
            live: 0,
        }
    }

    /// Number of live entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.live
    }

    /// Returns `true` when no live entries exist.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    /// Allocates a slot and returns its handle.
    pub fn insert(&mut self, value: T) -> ArenaHandle {
        self.live += 1;
        if let Some(slot_idx) = self.free.pop() {
            let slot = &mut self.slots[slot_idx as usize];
            slot.generation = slot.generation.wrapping_add(1).max(1);
            slot.value = Some(value);
            ArenaHandle {
                slot: slot_idx,
                generation: slot.generation,
                kind: self.kind,
            }
        } else {
            let slot_idx = u32::try_from(self.slots.len()).unwrap_or(u32::MAX);
            self.slots.push(Slot {
                generation: 1,
                value: Some(value),
            });
            ArenaHandle {
                slot: slot_idx,
                generation: 1,
                kind: self.kind,
            }
        }
    }

    /// Resolves a handle to a shared reference, rejecting stale generations.
    pub fn get(&self, handle: ArenaHandle) -> Result<&T, BranchError> {
        self.check(handle)?;
        let slot = &self.slots[handle.slot as usize];
        slot.value.as_ref().ok_or(BranchError::HandleExpired {
            kind: self.kind.as_str(),
            id: u64::from(handle.slot),
            expected_gen: handle.generation,
            actual_gen: None,
        })
    }

    /// Resolves a handle to a mutable reference, rejecting stale generations.
    pub fn get_mut(&mut self, handle: ArenaHandle) -> Result<&mut T, BranchError> {
        self.check(handle)?;
        let slot = &mut self.slots[handle.slot as usize];
        slot.value.as_mut().ok_or(BranchError::HandleExpired {
            kind: self.kind.as_str(),
            id: u64::from(handle.slot),
            expected_gen: handle.generation,
            actual_gen: None,
        })
    }

    /// Resolves two distinct handles to mutable references in one borrow.
    ///
    /// Needed for operations that read one live entry while writing another
    /// (e.g., stream-ordered slab-to-slab copies); same-handle pairs are
    /// rejected rather than aliasing two `&mut`s to one slot.
    pub fn get2_mut(
        &mut self,
        a: ArenaHandle,
        b: ArenaHandle,
    ) -> Result<(&mut T, &mut T), BranchError> {
        if a == b {
            return Err(BranchError::InvalidConfig {
                detail: "handle pair must be distinct".to_string(),
            });
        }
        self.check(a)?;
        self.check(b)?;
        let (i, j) = (a.slot as usize, b.slot as usize);
        let (lo, hi, a_is_lo) = if i < j { (i, j, true) } else { (j, i, false) };
        let (head, tail) = self.slots.split_at_mut(hi);
        // `check` above guarantees both slots hold live values with matching
        // generations; a missing value here is impossible in a single thread.
        let lo_val = head[lo].value.as_mut().expect("checked slot is live");
        let hi_val = tail[0].value.as_mut().expect("checked slot is live");
        Ok(if a_is_lo {
            (lo_val, hi_val)
        } else {
            (hi_val, lo_val)
        })
    }

    /// Removes the entry, returning it; the slot generation is bumped on reuse.
    pub fn remove(&mut self, handle: ArenaHandle) -> Result<T, BranchError> {
        self.check(handle)?;
        let slot = &mut self.slots[handle.slot as usize];
        let value = slot.value.take().ok_or(BranchError::HandleExpired {
            kind: self.kind.as_str(),
            id: u64::from(handle.slot),
            expected_gen: handle.generation,
            actual_gen: None,
        })?;
        self.free.push(handle.slot);
        self.live -= 1;
        Ok(value)
    }

    /// Validates a handle's kind and generation without returning the value.
    pub fn check(&self, handle: ArenaHandle) -> Result<(), BranchError> {
        if handle.kind != self.kind {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "handle kind mismatch: expected {}, found {}",
                    self.kind.as_str(),
                    handle.kind.as_str()
                ),
            });
        }
        let actual = self
            .slots
            .get(handle.slot as usize)
            .and_then(|s| s.value.as_ref().map(|_| s.generation));
        if actual == Some(handle.generation) {
            Ok(())
        } else {
            Err(BranchError::HandleExpired {
                kind: self.kind.as_str(),
                id: u64::from(handle.slot),
                expected_gen: handle.generation,
                actual_gen: actual,
            })
        }
    }
}
