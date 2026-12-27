//! Strongly typed identifiers and generation-checked handles (Invariant C1).

use std::fmt;
use std::str::FromStr;

use crate::error::BranchError;

macro_rules! define_u64_id {
    ($(#[$doc:meta])* $name:ident, $prefix:literal) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(u64);

        impl $name {
            /// Creates a new typed identifier from a raw integer value.
            #[must_use]
            pub const fn new(raw: u64) -> Self {
                Self(raw)
            }

            /// Returns the underlying integer value.
            #[must_use]
            pub const fn get(self) -> u64 {
                self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}-{}", $prefix, self.0)
            }
        }

        impl FromStr for $name {
            type Err = BranchError;

            fn from_str(s: &str) -> Result<Self, Self::Err> {
                let prefix = concat!($prefix, "-");
                let digits = s.strip_prefix(prefix).unwrap_or(s);
                let raw = digits.parse::<u64>().map_err(|_| BranchError::InvalidConfig {
                    detail: format!("invalid {} identifier: {s:?}", stringify!($name)),
                })?;
                Ok(Self(raw))
            }
        }
    };
}

define_u64_id!(
    /// Identifier for an encoded or forked world state.
    StateId,
    "state"
);
define_u64_id!(
    /// Identifier for a memory slab in the state arena.
    SlabId,
    "slab"
);
define_u64_id!(
    /// Identifier for a hypothetical rollout branch.
    BranchId,
    "branch"
);
define_u64_id!(
    /// Identifier for a rollout execution request.
    ExecId,
    "exec"
);
define_u64_id!(
    /// Identifier for a GPU stream.
    StreamId,
    "stream"
);
define_u64_id!(
    /// Identifier for a completion event gating deferred slab reclamation.
    EventId,
    "event"
);
define_u64_id!(
    /// Identifier for a [`crate::ledger::MemoryLedger`] reservation.
    ReservationId,
    "resv"
);

/// Human-readable identifier for a registered model adapter.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelId(String);

impl ModelId {
    /// Creates a new validated model identifier.
    ///
    /// Rejects empty or whitespace-only identifiers.
    pub fn new(raw: impl Into<String>) -> Result<Self, BranchError> {
        let s = raw.into();
        if s.trim().is_empty() {
            return Err(BranchError::InvalidConfig {
                detail: "model id must not be empty".to_string(),
            });
        }
        Ok(Self(s))
    }

    /// Returns the model identifier string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Generation-checked external handle preventing ABA and use-after-free bugs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VersionedHandle<T> {
    /// Slot identifier.
    pub id: T,
    /// Monotonic generation assigned when the slot was allocated.
    pub generation: u64,
}

impl<T: Copy> VersionedHandle<T> {
    /// Creates a new generation-checked handle.
    #[must_use]
    pub const fn new(id: T, generation: u64) -> Self {
        Self { id, generation }
    }

    /// Checks that `actual_generation` matches this handle's generation.
    pub fn check_generation(
        &self,
        kind: &'static str,
        raw_id: u64,
        actual_generation: Option<u64>,
    ) -> Result<(), BranchError> {
        if actual_generation == Some(self.generation) {
            Ok(())
        } else {
            Err(BranchError::HandleExpired {
                kind,
                id: raw_id,
                expected_gen: self.generation,
                actual_gen: actual_generation,
            })
        }
    }
}

/// Generation-checked handle to a world state.
pub type StateHandle = VersionedHandle<StateId>;
/// Generation-checked handle to an arena slab.
pub type SlabHandle = VersionedHandle<SlabId>;
/// Generation-checked handle to a rollout branch.
pub type BranchHandle = VersionedHandle<BranchId>;
/// Generation-checked handle to an execution request.
pub type ExecHandle = VersionedHandle<ExecId>;
