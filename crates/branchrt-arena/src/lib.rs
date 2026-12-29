//! BranchRT state arena (v0.2 slice).
//!
//! Implements the arena half of the blueprint invariants on a backend
//! abstraction with a CPU/mock backend: generational handles (C1), immutable
//! prefix slabs with copy-on-write (C2), stream/event-ordered reclamation
//! (C3, M4), fixed-capacity ring buffers, bounded pinned staging (M1/H2), and
//! DLPack descriptor validation (D2/D3). All device bytes are admitted through
//! `branchrt-core`'s five-bucket [`MemoryLedger`] (M1/M2); no dtype is ever
//! changed implicitly (M3).

pub mod backend;
pub mod cow;
pub mod dlpack;
pub mod event;
pub mod handle;
pub mod prefix;
pub mod ring;
pub mod slab;
pub mod staging;

pub mod arena;

pub use arena::{Arena, ArenaConfig};
pub use backend::{Buffer, CpuBackend, DeviceKind, MemoryBackend};
pub use cow::{new_release_queue, BlockKey, CowBlockTable, SlabReleaseQueue};
pub use dlpack::{DlDeviceType, DlTensorSpec, DLPACK_FLAG_BITMASK_READ_ONLY};
pub use event::{EventBackend, EventStatus, MockEventBackend};
pub use handle::{ArenaHandle, HandleKind, HandleTable};
pub use prefix::PrefixHandle;
pub use ring::RingBuffer;
pub use slab::{Slab, SlabPool, SlabRole};
pub use staging::{PinnedStagingPool, StagingLease};
