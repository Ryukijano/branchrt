//! Fixed-capacity ring buffer for sliding-window / KV-roll state.
//!
//! Replaces per-step `torch.cat` history rebuilds: appends write into the
//! next slot in place, oldest entries evict on wraparound, and the live
//! window is readable in logical order without reallocation.

use std::collections::VecDeque;

use branchrt_core::BranchError;

/// Fixed-capacity ring of equally sized slots.
#[derive(Debug)]
pub struct RingBuffer {
    capacity: usize,
    slot_bytes: usize,
    /// Physical slot storage (`capacity` entries).
    slots: Vec<Vec<u8>>,
    /// Logical order: front = oldest live slot index.
    order: VecDeque<usize>,
    next_slot: usize,
    /// Total appends since creation (monotonic sequence base).
    appended: u64,
}

impl RingBuffer {
    /// Creates a ring of `capacity` slots, each `slot_bytes` long.
    pub fn new(capacity: usize, slot_bytes: usize) -> Result<Self, BranchError> {
        if capacity == 0 {
            return Err(BranchError::InvalidConfig {
                detail: "ring capacity must be > 0".into(),
            });
        }
        if slot_bytes == 0 {
            return Err(BranchError::InvalidConfig {
                detail: "ring slot_bytes must be > 0".into(),
            });
        }
        Ok(Self {
            capacity,
            slot_bytes,
            slots: vec![vec![0_u8; slot_bytes]; capacity],
            order: VecDeque::with_capacity(capacity),
            next_slot: 0,
            appended: 0,
        })
    }

    /// Maximum number of live entries.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of live entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// Returns `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// Total appends since creation (monotonic sequence counter).
    #[must_use]
    pub const fn appended(&self) -> u64 {
        self.appended
    }

    /// Appends `data` (`slot_bytes` long), evicting the oldest entry when full.
    ///
    /// Returns the physical slot index written and, on wraparound, the slot
    /// that was evicted.
    pub fn push(&mut self, data: &[u8]) -> Result<(usize, Option<usize>), BranchError> {
        if data.len() != self.slot_bytes {
            return Err(BranchError::ShapeOrStrideMismatch {
                detail: format!(
                    "ring slot write size mismatch: expected {} B, got {} B",
                    self.slot_bytes,
                    data.len()
                ),
            });
        }
        let slot = self.next_slot;
        let evicted = if self.order.len() == self.capacity {
            self.order.pop_front()
        } else {
            None
        };
        self.slots[slot].copy_from_slice(data);
        self.order.push_back(slot);
        self.next_slot = (self.next_slot + 1) % self.capacity;
        self.appended += 1;
        Ok((slot, evicted))
    }

    /// Reads the `n`-th newest live entry (`0` = most recent).
    pub fn get_recent(&self, n: usize) -> Result<&[u8], BranchError> {
        let len = self.order.len();
        if n >= len {
            return Err(BranchError::InvalidConfig {
                detail: format!("ring index {n} out of range ({len} live)"),
            });
        }
        let slot = self.order[len - 1 - n];
        Ok(&self.slots[slot])
    }

    /// Live entries oldest → newest.
    pub fn iter_chronological(&self) -> impl Iterator<Item = &[u8]> {
        self.order.iter().map(|&i| self.slots[i].as_slice())
    }

    /// Byte size of the whole ring (for ledger accounting).
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        (self.capacity * self.slot_bytes) as u64
    }
}
