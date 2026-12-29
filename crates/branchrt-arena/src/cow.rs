//! Copy-on-write block table for forked state (Invariants C2, M3).
//!
//! A table maps logical [`BlockKey`]s to slab handles plus shared ownership
//! state. Forking a table shares blocks (refcount += 1, `copy_bytes == 0`);
//! writing a shared or frozen block first clones it into a private slab — the
//! classic CoW path that keeps `fork_state` free of silent copies.
//!
//! Ownership semantics:
//!
//! - each table entry owns exactly one reference to its slab;
//! - references created by `insert_private` may be shared only through
//!   [`CowBlockTable::fork_shared`], so every entry in a fork lineage shares
//!   one atomic refcount;
//! - `release_ref` removes that table entry exactly once and reports the slab
//!   only for the atomic 1 → 0 transition;
//! - `cow_rebind` detaches the table from the old slab and reports through
//!   [`CowRebindOutcome::release`] whether that detach was the final reference;
//! - dropping a table abandons its references and decrements their refcounts.
//!   A table cannot itself perform stream-ordered slab reclamation (the arena
//!   owns the event backend), so when it carries a [`SlabReleaseQueue`] the
//!   final `1 → 0` transition enqueues the slab for the owning arena to drain
//!   event-gated; without a queue, integrations must still drain explicit
//!   releases before dropping the final state object.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use branchrt_core::{BranchError, DType};

use crate::handle::ArenaHandle;

/// Shared sink for slabs whose final table reference was released by `Drop`.
///
/// Dropping a table cannot run stream-ordered reclamation itself — the arena
/// owns the event backend — so the final `1 → 0` transition pushes the slab
/// handle here instead of leaking it silently. The arena drains the queue
/// inside [`crate::arena::Arena::reclaim_ready`] /
/// [`crate::arena::Arena::drain_release_queue`], beginning release behind a
/// fresh completion event per slab (Invariant C3/M4).
pub type SlabReleaseQueue = Arc<Mutex<Vec<ArenaHandle>>>;

/// Creates an empty release queue for `with_release_queue`/`attach_release_queue`.
#[must_use]
pub fn new_release_queue() -> SlabReleaseQueue {
    Arc::new(Mutex::new(Vec::new()))
}

/// Logical block identifier inside a [`CowBlockTable`]
/// (e.g., `("kv", layer, kind)` flattened by the caller).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockKey(pub String);

/// Shared logical refcount for one slab lineage.
///
/// This is a manual logical count rather than `Arc::strong_count`: releasing a
/// reference must synchronously and race-freely report the exact 1 → 0
/// transition to the caller so the arena can begin stream-ordered reclamation.
/// `Arc` only shares the cell between sibling tables; it is not the logical
/// ownership count itself.
#[derive(Debug)]
struct CowOwnership {
    refs: AtomicU32,
}

impl CowOwnership {
    fn private() -> Arc<Self> {
        Arc::new(Self {
            refs: AtomicU32::new(1),
        })
    }

    fn count(&self) -> u32 {
        self.refs.load(Ordering::Acquire)
    }

    fn add_ref(&self) {
        let mut current = self.refs.load(Ordering::Acquire);
        loop {
            let Some(next) = current.checked_add(1) else {
                // Reaching u32::MAX live branch tables is not representable in
                // memory. Panic before mutating the counter rather than
                // wrapping or silently saturating into a permanent leak.
                panic!("copy-on-write refcount overflow");
            };
            match self.refs.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(actual) => current = actual,
            }
        }
    }

    /// Removes one logical reference.
    ///
    /// Returns `true` only for the atomic 1 → 0 transition. A zero count is
    /// defensive evidence of ownership corruption and is rejected without
    /// mutating the counter.
    fn release_ref(&self) -> Result<bool, ()> {
        let mut current = self.refs.load(Ordering::Acquire);
        loop {
            if current == 0 {
                return Err(());
            }
            let next = current - 1;
            match self.refs.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(next == 0),
                Err(actual) => current = actual,
            }
        }
    }
}

/// One CoW-tracked block.
///
/// The public slab/dtype/byte/frozen fields are read-only metadata exposed
/// through [`CowBlockTable::get`]. The shared ownership cell is private so
/// safe callers cannot fork or clone a block behind the table's back.
#[derive(Debug)]
pub struct CowBlock {
    /// Slab holding the bytes (may be shared with other tables).
    pub slab: ArenaHandle,
    ownership: Arc<CowOwnership>,
    /// Storage dtype; never changed implicitly on fork/write (Invariant M3).
    pub dtype: DType,
    /// Block size in bytes.
    pub bytes: u64,
    /// True while the block points at a frozen prefix slab.
    pub frozen: bool,
}

impl CowBlock {
    fn private(slab: ArenaHandle, dtype: DType, bytes: u64) -> Self {
        Self {
            slab,
            ownership: CowOwnership::private(),
            dtype,
            bytes,
            frozen: false,
        }
    }

    fn forked(&self) -> Self {
        self.ownership.add_ref();
        Self {
            slab: self.slab,
            ownership: Arc::clone(&self.ownership),
            dtype: self.dtype,
            bytes: self.bytes,
            frozen: self.frozen,
        }
    }

    /// Current number of table entries sharing this slab lineage.
    #[must_use]
    pub fn refcount(&self) -> u32 {
        self.ownership.count()
    }

    /// Releases this entry's logical reference.
    ///
    /// Returns `true` when this was the final table reference. Underflow is
    /// represented as `Err(())` so the caller can attach its block key.
    fn release_ref(&self) -> Result<bool, ()> {
        self.ownership.release_ref()
    }
}

/// Result of rebinding a block to its private copy.
///
/// `old_slab` is always the slab this table stopped referencing. `release` is
/// `Some(old_slab)` only when the rebind removed the final table reference;
/// the caller must pass that handle through the arena's stream-ordered release
/// path. When other tables still share the slab, `release` is `None` and the
/// handle must not be freed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use = "inspect release and pass any final slab through stream-ordered arena release"]
pub struct CowRebindOutcome {
    /// Slab detached by this table.
    pub old_slab: ArenaHandle,
    /// Final detached slab requiring arena release, or `None` if still shared.
    pub release: Option<ArenaHandle>,
}

/// Copy-on-write block table for one state/branch.
#[derive(Debug, Default)]
pub struct CowBlockTable {
    blocks: BTreeMap<BlockKey, CowBlock>,
    /// Sink for slabs orphaned by a dropped table; shared across the fork
    /// lineage so the last surviving table reports each slab exactly once.
    release_queue: Option<SlabReleaseQueue>,
}

impl CowBlockTable {
    /// Creates an empty table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty table that enqueues final slabs on drop.
    #[must_use]
    pub fn with_release_queue(queue: SlabReleaseQueue) -> Self {
        Self {
            blocks: BTreeMap::new(),
            release_queue: Some(queue),
        }
    }

    /// Attaches (or replaces) the drop-time release queue.
    pub fn set_release_queue(&mut self, queue: SlabReleaseQueue) {
        self.release_queue = Some(queue);
    }

    /// The queue this table reports orphaned slabs to, if any.
    #[must_use]
    pub fn release_queue(&self) -> Option<SlabReleaseQueue> {
        self.release_queue.clone()
    }

    /// Inserts a privately owned block (refcount 1).
    ///
    /// Fails closed rather than overwriting an existing key or claiming a
    /// second private ownership reference to a slab already present in this
    /// table. To reuse a key, release the old reference first. Sharing outside
    /// `fork_shared` is outside this type's ownership contract.
    pub fn insert_private(
        &mut self,
        key: BlockKey,
        slab: ArenaHandle,
        dtype: DType,
        bytes: u64,
    ) -> Result<(), BranchError> {
        if self.blocks.contains_key(&key) {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "block {:?} already exists; release it before reinsertion",
                    key.0
                ),
            });
        }
        if self.blocks.values().any(|block| block.slab == slab) {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "slab {:?} is already tracked by this table; private duplicate ownership forbidden",
                    slab
                ),
            });
        }
        self.blocks
            .insert(key, CowBlock::private(slab, dtype, bytes));
        Ok(())
    }

    /// Marks an existing block as pointing at a frozen prefix slab.
    ///
    /// The flag is copied into children when they are forked. Callers must
    /// freeze prefix blocks before sharing them; the arena's frozen-slab write
    /// barrier remains the authoritative enforcement layer.
    pub fn mark_frozen(&mut self, key: &BlockKey) -> Result<(), BranchError> {
        self.blocks
            .get_mut(key)
            .ok_or_else(|| BranchError::InvalidConfig {
                detail: format!("unknown block {:?}", key.0),
            })?
            .frozen = true;
        Ok(())
    }

    /// Forks the table: every block is shared and its refcount incremented.
    ///
    /// Returns the child table. `copy_bytes == 0` by construction. This takes
    /// `&self` because the shared refcount is updated through interior
    /// atomics; callers still must serialize fork versus write decisions at
    /// the scheduler/state lifecycle layer.
    #[must_use]
    pub fn fork_shared(&self) -> Self {
        let mut child = Self {
            blocks: BTreeMap::new(),
            release_queue: self.release_queue.clone(),
        };
        for (key, block) in &self.blocks {
            child.blocks.insert(key.clone(), block.forked());
        }
        child
    }

    /// Decides whether writing `key` requires a private copy first.
    ///
    /// True when the block is shared (`refcount > 1`) or frozen (prefix). This
    /// is a snapshot decision; concurrent branch forks must be serialized by
    /// the owning scheduler before it is acted upon.
    pub fn needs_cow(&self, key: &BlockKey) -> Result<bool, BranchError> {
        let block = self.blocks.get(key).ok_or(BranchError::InvalidConfig {
            detail: format!("unknown block {:?}", key.0),
        })?;
        Ok(block.refcount() > 1 || block.frozen)
    }

    /// Rebinds `key` to a freshly cloned private slab, detaching this table's
    /// reference to the old shared slab.
    ///
    /// Fails closed without changing either ownership cell if the block is
    /// already private and unfrozen, if `new_dtype` differs (Invariant M3
    /// forbids silent casts), or if `new_slab` is already tracked by this
    /// table and therefore is not a fresh private allocation.
    ///
    /// The returned [`CowRebindOutcome`] is explicit about the old slab's
    /// lifetime: only `outcome.release` may be handed to the arena for
    /// stream-ordered reclamation.
    pub fn cow_rebind(
        &mut self,
        key: &BlockKey,
        new_slab: ArenaHandle,
        new_dtype: DType,
    ) -> Result<CowRebindOutcome, BranchError> {
        let (old_slab, dtype, bytes, frozen, shared) = {
            let block = self.blocks.get(key).ok_or(BranchError::InvalidConfig {
                detail: format!("unknown block {:?}", key.0),
            })?;
            (
                block.slab,
                block.dtype,
                block.bytes,
                block.frozen,
                block.refcount() > 1,
            )
        };
        if !(shared || frozen) {
            return Err(BranchError::InvalidConfig {
                detail: format!("block {:?} is already privately mutable", key.0),
            });
        }
        branchrt_core::checked_same_dtype(dtype, new_dtype)?;
        if self.blocks.values().any(|block| block.slab == new_slab) {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "new slab {:?} for block {:?} is already tracked by this table",
                    new_slab, key.0
                ),
            });
        }

        // Allocate the replacement ownership cell before detaching the old
        // reference; failure therefore cannot strand ownership bookkeeping.
        let replacement = CowBlock::private(new_slab, dtype, bytes);
        let hit_zero = {
            let block = self
                .blocks
                .get_mut(key)
                .ok_or_else(|| BranchError::InvalidConfig {
                    detail: format!("unknown block {:?}", key.0),
                })?;
            block.release_ref().map_err(|()| refcount_underflow(key))?
        };
        if let Some(block) = self.blocks.get_mut(key) {
            *block = replacement;
        }
        Ok(CowRebindOutcome {
            old_slab,
            release: hit_zero.then_some(old_slab),
        })
    }

    /// Releases this table's one reference to `key` and removes the entry.
    ///
    /// Returns the slab only when this was the final reference in the fork
    /// lineage; the caller then releases it through the arena. A repeated
    /// release fails as an unknown block rather than decrementing again, so
    /// double release cannot underflow the shared count.
    pub fn release_ref(&mut self, key: &BlockKey) -> Result<Option<ArenaHandle>, BranchError> {
        let hit_zero = {
            let block = self.blocks.get(key).ok_or(BranchError::InvalidConfig {
                detail: format!("unknown block {:?}", key.0),
            })?;
            block.release_ref().map_err(|()| refcount_underflow(key))?
        };
        let slab = self
            .blocks
            .remove(key)
            .map(|block| block.slab)
            .ok_or_else(|| BranchError::InvalidConfig {
                detail: format!("unknown block {:?}", key.0),
            })?;
        Ok(hit_zero.then_some(slab))
    }

    /// Looks up a block.
    pub fn get(&self, key: &BlockKey) -> Result<&CowBlock, BranchError> {
        self.blocks.get(key).ok_or(BranchError::InvalidConfig {
            detail: format!("unknown block {:?}", key.0),
        })
    }

    /// Number of tracked blocks.
    #[must_use]
    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    /// Returns `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
}

impl Drop for CowBlockTable {
    fn drop(&mut self) {
        // Abandoned table entries no longer own references. This keeps
        // survivors' sharing decisions accurate, and — when the table carries
        // a release queue — each final (1 → 0) slab is reported for
        // stream-ordered reclamation by the owning arena rather than leaked.
        for block in self.blocks.values() {
            if let Ok(true) = block.release_ref() {
                if let Some(queue) = &self.release_queue {
                    if let Ok(mut pending) = queue.lock() {
                        pending.push(block.slab);
                    }
                }
            }
        }
    }
}

fn refcount_underflow(key: &BlockKey) -> BranchError {
    BranchError::InvalidConfig {
        detail: format!("block {:?} refcount underflow", key.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handle::HandleKind;

    fn fake_slab(slot: u32) -> ArenaHandle {
        ArenaHandle {
            slot,
            generation: 1,
            kind: HandleKind::Slab,
        }
    }

    #[test]
    fn corrupted_zero_refcount_fails_closed_without_losing_entry() {
        let key = BlockKey("kv.layer0.k".into());
        let shared = fake_slab(90);
        let private = fake_slab(91);
        let mut table = CowBlockTable::new();
        table
            .insert_private(key.clone(), shared, DType::F16, 128)
            .unwrap();

        // This state is unreachable through the public API. Corrupt the cell
        // directly to prove the defensive underflow branch neither mutates the
        // count nor drops the entry as a side effect.
        table
            .blocks
            .get_mut(&key)
            .unwrap()
            .ownership
            .refs
            .store(0, Ordering::SeqCst);

        let err = table.release_ref(&key).unwrap_err();
        assert_eq!(err.code(), branchrt_core::ErrorCode::InvalidConfig);
        assert!(err.to_string().contains("refcount underflow"));
        assert_eq!(table.get(&key).unwrap().slab, shared);
        assert_eq!(table.get(&key).unwrap().refcount(), 0);

        table.blocks.get_mut(&key).unwrap().frozen = true;
        let err = table.cow_rebind(&key, private, DType::F16).unwrap_err();
        assert_eq!(err.code(), branchrt_core::ErrorCode::InvalidConfig);
        assert!(err.to_string().contains("refcount underflow"));
        assert_eq!(table.get(&key).unwrap().slab, shared);
        assert_eq!(table.get(&key).unwrap().refcount(), 0);
    }
}
