//! Copy-on-write block table for forked state (Invariants C2, M3).
//!
//! A table maps logical [`BlockKey`]s to slab handles plus a refcount. Forking
//! a table shares blocks (refcount += 1, `copy_bytes == 0`); writing a shared
//! block first clones it into a private slab — the classic CoW path that keeps
//! `fork_state` free of silent copies.

use std::collections::BTreeMap;

use branchrt_core::{BranchError, DType};

use crate::handle::ArenaHandle;

/// Logical block identifier inside a [`CowBlockTable`]
/// (e.g., `("kv", layer, kind)` flattened by the caller).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockKey(pub String);

/// One CoW-tracked block.
#[derive(Debug, Clone, Copy)]
pub struct CowBlock {
    /// Slab holding the bytes (may be shared with other tables).
    pub slab: ArenaHandle,
    /// Number of tables referencing this block.
    pub refcount: u32,
    /// Storage dtype; never changed implicitly on fork/write (Invariant M3).
    pub dtype: DType,
    /// Block size in bytes.
    pub bytes: u64,
    /// True while the block points at a frozen prefix slab.
    pub frozen: bool,
}

/// Copy-on-write block table for one state/branch.
#[derive(Debug, Default)]
pub struct CowBlockTable {
    blocks: BTreeMap<BlockKey, CowBlock>,
}

impl CowBlockTable {
    /// Creates an empty table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a privately owned block (refcount 1).
    pub fn insert_private(&mut self, key: BlockKey, slab: ArenaHandle, dtype: DType, bytes: u64) {
        self.blocks.insert(
            key,
            CowBlock {
                slab,
                refcount: 1,
                dtype,
                bytes,
                frozen: false,
            },
        );
    }

    /// Marks an existing block as pointing at a frozen prefix slab.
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
    /// Returns the child table. `copy_bytes == 0` by construction.
    pub fn fork_shared(&mut self) -> Self {
        let mut child = Self::new();
        for (k, b) in self.blocks.iter_mut() {
            b.refcount = b.refcount.saturating_add(1);
            child.blocks.insert(k.clone(), *b);
        }
        child
    }

    /// Decides whether writing `key` requires a private copy first.
    ///
    /// True when the block is shared (`refcount > 1`) or frozen (prefix).
    pub fn needs_cow(&self, key: &BlockKey) -> Result<bool, BranchError> {
        let b = self.blocks.get(key).ok_or(BranchError::InvalidConfig {
            detail: format!("unknown block {:?}", key.0),
        })?;
        Ok(b.refcount > 1 || b.frozen)
    }

    /// Rebinds `key` to a freshly cloned private slab, decrementing the old
    /// block's refcount in `parent`/`siblings` bookkeeping.
    ///
    /// Fails closed if the block is already private and unfrozen (no CoW
    /// needed — caller should have written in place) or if `new_dtype`
    /// differs (Invariant M3 forbids silent casts).
    pub fn cow_rebind(
        &mut self,
        key: &BlockKey,
        new_slab: ArenaHandle,
        new_dtype: DType,
    ) -> Result<ArenaHandle, BranchError> {
        let b = self.blocks.get_mut(key).ok_or(BranchError::InvalidConfig {
            detail: format!("unknown block {:?}", key.0),
        })?;
        if !(b.refcount > 1 || b.frozen) {
            return Err(BranchError::InvalidConfig {
                detail: format!("block {:?} is already privately mutable", key.0),
            });
        }
        branchrt_core::checked_same_dtype(b.dtype, new_dtype)?;
        let old = b.slab;
        *b = CowBlock {
            slab: new_slab,
            refcount: 1,
            dtype: b.dtype,
            bytes: b.bytes,
            frozen: false,
        };
        Ok(old)
    }

    /// Releases one reference to `key`; returns the slab if it hit zero
    /// (caller then releases it through the arena).
    pub fn release_ref(&mut self, key: &BlockKey) -> Result<Option<ArenaHandle>, BranchError> {
        let b = self.blocks.get_mut(key).ok_or(BranchError::InvalidConfig {
            detail: format!("unknown block {:?}", key.0),
        })?;
        if b.refcount == 0 {
            return Err(BranchError::InvalidConfig {
                detail: format!("block {:?} refcount underflow", key.0),
            });
        }
        b.refcount -= 1;
        if b.refcount == 0 {
            let slab = b.slab;
            self.blocks.remove(key);
            return Ok(Some(slab));
        }
        Ok(None)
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
