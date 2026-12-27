//! Immutable shared-prefix handles (Invariant C2).
//!
//! A [`PrefixHandle`] yields shared read views only. Requesting mutable access
//! fails closed; mutation requires an explicit copy-on-write fork into a
//! private slab (see [`crate::cow::CowBlockTable`]).

use branchrt_core::BranchError;

use crate::handle::ArenaHandle;
use crate::slab::{Slab, SlabPool};

/// Read-only handle over a frozen prefix slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixHandle {
    slab: ArenaHandle,
}

impl PrefixHandle {
    /// Freezes `slab` and wraps it as a shared prefix.
    pub fn freeze(pool: &mut SlabPool, slab: ArenaHandle) -> Result<Self, BranchError> {
        pool.get_mut(slab)?.is_frozen = true;
        Ok(Self { slab })
    }

    /// Underlying slab handle (still read-only through this type).
    #[must_use]
    pub const fn slab_handle(&self) -> ArenaHandle {
        self.slab
    }

    /// Shared byte view of the prefix contents.
    pub fn read<'a>(&self, pool: &'a SlabPool) -> Result<&'a [u8], BranchError> {
        Ok(pool.get(self.slab)?.buffer.as_slice())
    }

    /// Mutable access is structurally denied on a frozen prefix (C2).
    pub fn write(&self, _pool: &mut SlabPool) -> Result<(), BranchError> {
        Err(BranchError::InvalidConfig {
            detail: "immutable prefix: mutation requires copy-on-write fork".into(),
        })
    }

    /// Verifies the backing slab is still frozen.
    pub fn is_frozen(&self, pool: &SlabPool) -> Result<bool, BranchError> {
        Ok(pool.get(self.slab)?.is_frozen)
    }
}

/// Clones prefix bytes into a private mutable slab (the copy half of CoW).
///
/// The caller is responsible for ledger admission of `dst` before calling.
pub fn cow_clone_bytes(src: &Slab, dst: &mut Slab) -> Result<(), BranchError> {
    if dst.is_frozen {
        return Err(BranchError::InvalidConfig {
            detail: "cannot CoW-clone into a frozen slab".into(),
        });
    }
    if dst.bytes() != src.bytes() {
        return Err(BranchError::ShapeOrStrideMismatch {
            detail: format!(
                "CoW clone size mismatch: src {} B, dst {} B",
                src.bytes(),
                dst.bytes()
            ),
        });
    }
    dst.buffer
        .as_mut_slice()
        .copy_from_slice(src.buffer.as_slice());
    Ok(())
}
