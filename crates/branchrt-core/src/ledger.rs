//! Five-bucket, unified-memory-aware memory budget accounting (Invariants M1–M4).

use std::collections::BTreeMap;

use crate::dtype::DeviceArch;
use crate::error::BranchError;
use crate::ids::{EventId, ExecId, ReservationId, SlabId};

/// Named accounting buckets tracked by [`MemoryLedger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryBucket {
    /// Model and encoder weights resident in device memory.
    Weights,
    /// Shared immutable root state and prefix KV slabs.
    ImmutablePrefix,
    /// Per-branch mutable CoW slabs and ring buffers.
    CowMutable,
    /// Transient scratch and cache-fill workspace (e.g., `+1x KV` roll spike).
    TransientWorkspace,
    /// Bounded page-locked host staging memory.
    HostPinnedStaging,
}

/// Exact byte breakdown across the five required accounting buckets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MemoryBuckets {
    /// Resident model/encoder weights bytes.
    pub weights_bytes: u64,
    /// Shared immutable prefix bytes.
    pub immutable_prefix_bytes: u64,
    /// Per-branch mutable CoW/ring bytes.
    pub cow_mutable_bytes: u64,
    /// Transient workspace/scratch bytes (including cache-fill spikes).
    pub transient_workspace_bytes: u64,
    /// Page-locked host staging bytes.
    pub host_pinned_staging_bytes: u64,
}

impl MemoryBuckets {
    /// Returns a zeroed bucket breakdown.
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            weights_bytes: 0,
            immutable_prefix_bytes: 0,
            cow_mutable_bytes: 0,
            transient_workspace_bytes: 0,
            host_pinned_staging_bytes: 0,
        }
    }

    /// Sums the four GPU-resident buckets (excludes host-pinned staging).
    pub fn device_total(&self) -> Result<u64, BranchError> {
        self.weights_bytes
            .checked_add(self.immutable_prefix_bytes)
            .and_then(|v| v.checked_add(self.cow_mutable_bytes))
            .and_then(|v| v.checked_add(self.transient_workspace_bytes))
            .ok_or_else(|| BranchError::InvalidConfig {
                detail: "device memory bucket sum overflow".to_string(),
            })
    }

    /// Sums all five buckets (device + host-pinned staging).
    pub fn total_all(&self) -> Result<u64, BranchError> {
        self.device_total()?
            .checked_add(self.host_pinned_staging_bytes)
            .ok_or_else(|| BranchError::InvalidConfig {
                detail: "total memory bucket sum overflow".to_string(),
            })
    }

    /// Returns bytes charged against the primary device ceiling.
    ///
    /// On unified-memory architectures (e.g., GB10 `sm_121`), host-pinned staging
    /// shares physical DRAM with GPU allocations and counts toward the same ceiling.
    /// On discrete GPUs (H200/L40S/GH200 HBM3e pool), only the four device buckets
    /// count toward `budget_bytes` (while `host_pinned_limit_bytes` caps staging separately).
    pub fn accounted_bytes(&self, unified_memory: bool) -> Result<u64, BranchError> {
        if unified_memory {
            self.total_all()
        } else {
            self.device_total()
        }
    }

    /// Fixed (non-per-candidate) bytes charged against the primary ceiling.
    pub fn fixed_accounted_bytes(&self, unified_memory: bool) -> Result<u64, BranchError> {
        let base = self
            .weights_bytes
            .checked_add(self.immutable_prefix_bytes)
            .ok_or_else(|| BranchError::InvalidConfig {
                detail: "fixed memory bucket sum overflow".to_string(),
            })?;
        if unified_memory {
            base.checked_add(self.host_pinned_staging_bytes)
                .ok_or_else(|| BranchError::InvalidConfig {
                    detail: "unified fixed memory bucket sum overflow".to_string(),
                })
        } else {
            Ok(base)
        }
    }

    /// Element-wise checked addition.
    pub fn checked_add(&self, other: &Self) -> Result<Self, BranchError> {
        let add = |a: u64, b: u64, label: &str| {
            a.checked_add(b).ok_or_else(|| BranchError::InvalidConfig {
                detail: format!("memory bucket overflow adding {label}"),
            })
        };
        Ok(Self {
            weights_bytes: add(self.weights_bytes, other.weights_bytes, "weights_bytes")?,
            immutable_prefix_bytes: add(
                self.immutable_prefix_bytes,
                other.immutable_prefix_bytes,
                "immutable_prefix_bytes",
            )?,
            cow_mutable_bytes: add(
                self.cow_mutable_bytes,
                other.cow_mutable_bytes,
                "cow_mutable_bytes",
            )?,
            transient_workspace_bytes: add(
                self.transient_workspace_bytes,
                other.transient_workspace_bytes,
                "transient_workspace_bytes",
            )?,
            host_pinned_staging_bytes: add(
                self.host_pinned_staging_bytes,
                other.host_pinned_staging_bytes,
                "host_pinned_staging_bytes",
            )?,
        })
    }

    /// Element-wise checked subtraction.
    pub fn checked_sub(&self, other: &Self) -> Result<Self, BranchError> {
        let sub = |a: u64, b: u64, label: &str| {
            a.checked_sub(b).ok_or_else(|| BranchError::InvalidConfig {
                detail: format!("memory bucket underflow subtracting {label}"),
            })
        };
        Ok(Self {
            weights_bytes: sub(self.weights_bytes, other.weights_bytes, "weights_bytes")?,
            immutable_prefix_bytes: sub(
                self.immutable_prefix_bytes,
                other.immutable_prefix_bytes,
                "immutable_prefix_bytes",
            )?,
            cow_mutable_bytes: sub(
                self.cow_mutable_bytes,
                other.cow_mutable_bytes,
                "cow_mutable_bytes",
            )?,
            transient_workspace_bytes: sub(
                self.transient_workspace_bytes,
                other.transient_workspace_bytes,
                "transient_workspace_bytes",
            )?,
            host_pinned_staging_bytes: sub(
                self.host_pinned_staging_bytes,
                other.host_pinned_staging_bytes,
                "host_pinned_staging_bytes",
            )?,
        })
    }
}

/// Lifecycle state of a ledger reservation (Invariant M4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReservationState {
    /// Actively reserved and potentially in use on device or host.
    Active,
    /// Release requested, awaiting completion of the recorded CUDA event before reclaim.
    PendingRelease {
        /// Event that must complete before bytes return to free capacity.
        event_id: EventId,
    },
    /// Reclaimed after event completion.
    Reclaimed,
}

/// Metadata record for one reservation in [`MemoryLedger`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LedgerReservation {
    /// Unique reservation identifier.
    pub id: ReservationId,
    /// Owning execution ID.
    pub exec_id: ExecId,
    /// Associated slab ID, if this reservation backs an arena slab.
    pub slab_id: Option<SlabId>,
    /// Reserved byte breakdown.
    pub buckets: MemoryBuckets,
    /// Current reclamation lifecycle state.
    pub state: ReservationState,
}

/// Configuration parameters for a [`MemoryLedger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryLedgerConfig {
    /// Total budget ceiling in bytes.
    pub budget_bytes: u64,
    /// Reserved safety margin withheld from admission (`effective = budget - margin`).
    pub safety_margin_bytes: u64,
    /// Optional separate ceiling for host-pinned staging bytes (useful on discrete GPUs).
    pub host_pinned_limit_bytes: Option<u64>,
    /// Target device architecture.
    pub arch: DeviceArch,
    /// Whether host-pinned staging shares physical DRAM with GPU allocations.
    pub unified_memory: bool,
}

impl MemoryLedgerConfig {
    /// Constructs a validated ledger configuration using the architecture's unified-memory flag.
    pub fn new(
        arch: DeviceArch,
        budget_bytes: u64,
        safety_margin_bytes: u64,
        host_pinned_limit_bytes: Option<u64>,
    ) -> Result<Self, BranchError> {
        if safety_margin_bytes > budget_bytes {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "safety_margin_bytes ({safety_margin_bytes}) exceeds budget_bytes ({budget_bytes})"
                ),
            });
        }
        Ok(Self {
            budget_bytes,
            safety_margin_bytes,
            host_pinned_limit_bytes,
            arch,
            unified_memory: arch.is_unified_memory(),
        })
    }

    /// Returns `budget_bytes - safety_margin_bytes`.
    #[must_use]
    pub const fn effective_ceiling(&self) -> u64 {
        self.budget_bytes.saturating_sub(self.safety_margin_bytes)
    }
}

/// Computes the largest feasible candidate chunk size below `requested_candidates`.
///
/// Returns `None` when fixed overhead leaves insufficient headroom for even one candidate
/// or when `per_candidate_bytes == 0`.
#[must_use]
pub fn suggest_chunk_size(
    remaining_budget_bytes: u64,
    fixed_request_bytes: u64,
    per_candidate_bytes: u64,
    requested_candidates: usize,
) -> Option<usize> {
    if per_candidate_bytes == 0 {
        return None;
    }
    let headroom = remaining_budget_bytes.checked_sub(fixed_request_bytes)?;
    let max_fit = headroom / per_candidate_bytes;
    let capped = usize::try_from(max_fit)
        .unwrap_or(usize::MAX)
        .min(requested_candidates);
    if capped == 0 {
        None
    } else {
        Some(capped)
    }
}

/// Hard-capped pre-flight admission and deferred-reclamation ledger.
#[derive(Debug, Clone)]
pub struct MemoryLedger {
    config: MemoryLedgerConfig,
    next_id: u64,
    active: MemoryBuckets,
    pending_release: MemoryBuckets,
    peak_accounted_bytes: u64,
    peak_host_pinned_bytes: u64,
    reservations: BTreeMap<ReservationId, LedgerReservation>,
}

impl MemoryLedger {
    /// Creates an empty ledger enforcing `config`.
    #[must_use]
    pub fn new(config: MemoryLedgerConfig) -> Self {
        Self {
            config,
            next_id: 1,
            active: MemoryBuckets::zero(),
            pending_release: MemoryBuckets::zero(),
            peak_accounted_bytes: 0,
            peak_host_pinned_bytes: 0,
            reservations: BTreeMap::new(),
        }
    }

    /// Returns the immutable ledger configuration.
    #[must_use]
    pub const fn config(&self) -> &MemoryLedgerConfig {
        &self.config
    }

    /// Bytes currently in [`ReservationState::Active`].
    #[must_use]
    pub const fn active_buckets(&self) -> MemoryBuckets {
        self.active
    }

    /// Bytes awaiting CUDA event completion in [`ReservationState::PendingRelease`].
    #[must_use]
    pub const fn pending_release_buckets(&self) -> MemoryBuckets {
        self.pending_release
    }

    /// Total occupied bytes (`active + pending_release`), still charged until reclaimed.
    pub fn occupied_buckets(&self) -> Result<MemoryBuckets, BranchError> {
        self.active.checked_add(&self.pending_release)
    }

    /// Total occupied bytes charged against the primary device ceiling.
    pub fn occupied_accounted_bytes(&self) -> Result<u64, BranchError> {
        self.occupied_buckets()?
            .accounted_bytes(self.config.unified_memory)
    }

    /// Remaining headroom below `budget_bytes - safety_margin_bytes`.
    pub fn available_bytes(&self) -> Result<u64, BranchError> {
        let occupied = self.occupied_accounted_bytes()?;
        Ok(self.config.effective_ceiling().saturating_sub(occupied))
    }

    /// High-water mark of accounted bytes observed over this ledger's lifetime.
    #[must_use]
    pub const fn peak_accounted_bytes(&self) -> u64 {
        self.peak_accounted_bytes
    }

    /// High-water mark of host-pinned staging bytes observed over this ledger's lifetime.
    #[must_use]
    pub const fn peak_host_pinned_bytes(&self) -> u64 {
        self.peak_host_pinned_bytes
    }

    /// Performs a dry-run pre-flight admission check without mutating ledger state.
    pub fn check_admission(
        &self,
        request: &MemoryBuckets,
        per_candidate_bytes: Option<u64>,
        requested_candidates: Option<usize>,
    ) -> Result<(), BranchError> {
        let occupied = self.occupied_buckets()?;
        let projected = occupied.checked_add(request)?;

        // Separate host-pinned cap check (protects host RAM on discrete GPUs too).
        if let Some(limit) = self.config.host_pinned_limit_bytes {
            if projected.host_pinned_staging_bytes > limit {
                return Err(BranchError::InsufficientMemoryBudget {
                    required_bytes: projected.host_pinned_staging_bytes,
                    available_bytes: limit,
                    suggested_chunk: None,
                    bucket: MemoryBucket::HostPinnedStaging,
                    unified_memory: self.config.unified_memory,
                });
            }
        }

        let ceiling = self.config.effective_ceiling();
        let occupied_accounted = occupied.accounted_bytes(self.config.unified_memory)?;
        let projected_accounted = projected.accounted_bytes(self.config.unified_memory)?;

        if projected_accounted > ceiling {
            let remaining = ceiling.saturating_sub(occupied_accounted);
            let fixed = request.fixed_accounted_bytes(self.config.unified_memory)?;
            let suggested_chunk = match (per_candidate_bytes, requested_candidates) {
                (Some(per_cand), Some(req_n)) => {
                    suggest_chunk_size(remaining, fixed, per_cand, req_n)
                }
                _ => None,
            };
            let bucket = primary_rejection_bucket(request, self.config.unified_memory);
            return Err(BranchError::InsufficientMemoryBudget {
                required_bytes: projected_accounted,
                available_bytes: ceiling,
                suggested_chunk,
                bucket,
                unified_memory: self.config.unified_memory,
            });
        }

        Ok(())
    }

    /// Atomically checks admission and records an [`ReservationState::Active`] reservation.
    pub fn reserve(
        &mut self,
        exec_id: ExecId,
        slab_id: Option<SlabId>,
        buckets: MemoryBuckets,
        per_candidate_bytes: Option<u64>,
        requested_candidates: Option<usize>,
    ) -> Result<ReservationId, BranchError> {
        self.check_admission(&buckets, per_candidate_bytes, requested_candidates)?;

        let new_active = self.active.checked_add(&buckets)?;
        let new_occupied = new_active.checked_add(&self.pending_release)?;
        let new_accounted = new_occupied.accounted_bytes(self.config.unified_memory)?;
        let new_host_pinned = new_occupied.host_pinned_staging_bytes;

        let id = ReservationId::new(self.next_id);
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| BranchError::InvalidConfig {
                detail: "reservation id counter overflow".to_string(),
            })?;

        self.active = new_active;
        self.peak_accounted_bytes = self.peak_accounted_bytes.max(new_accounted);
        self.peak_host_pinned_bytes = self.peak_host_pinned_bytes.max(new_host_pinned);

        self.reservations.insert(
            id,
            LedgerReservation {
                id,
                exec_id,
                slab_id,
                buckets,
                state: ReservationState::Active,
            },
        );
        Ok(id)
    }

    /// Marks a reservation as pending release behind `event_id`.
    ///
    /// Bytes remain counted against the ceiling until [`Self::mark_reclaimed`] is called
    /// after `event_id` completes (Invariant M4).
    pub fn begin_release(
        &mut self,
        reservation_id: ReservationId,
        event_id: EventId,
    ) -> Result<(), BranchError> {
        let resv =
            self.reservations
                .get_mut(&reservation_id)
                .ok_or(BranchError::HandleExpired {
                    kind: "reservation",
                    id: reservation_id.get(),
                    expected_gen: 1,
                    actual_gen: None,
                })?;

        if resv.state != ReservationState::Active {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "reservation {reservation_id} must be Active to begin release, found {:?}",
                    resv.state
                ),
            });
        }

        self.active = self.active.checked_sub(&resv.buckets)?;
        self.pending_release = self.pending_release.checked_add(&resv.buckets)?;
        resv.state = ReservationState::PendingRelease { event_id };
        Ok(())
    }

    /// Reclaims bytes once the guarding completion event finishes.
    ///
    /// Rejects double-reclamation and mismatched event IDs.
    pub fn mark_reclaimed(
        &mut self,
        reservation_id: ReservationId,
        completed_event: EventId,
    ) -> Result<MemoryBuckets, BranchError> {
        let resv = self
            .reservations
            .get(&reservation_id)
            .ok_or(BranchError::HandleExpired {
                kind: "reservation",
                id: reservation_id.get(),
                expected_gen: 1,
                actual_gen: None,
            })?;

        match resv.state {
            ReservationState::PendingRelease { event_id } if event_id == completed_event => {}
            ReservationState::PendingRelease { event_id } => {
                return Err(BranchError::InvalidConfig {
                    detail: format!(
                        "reservation {reservation_id} awaits {event_id}, not {completed_event}"
                    ),
                });
            }
            other => {
                return Err(BranchError::InvalidConfig {
                    detail: format!(
                        "reservation {reservation_id} must be PendingRelease to reclaim, found {other:?}"
                    ),
                });
            }
        }

        let reclaimed = resv.buckets;
        self.pending_release = self.pending_release.checked_sub(&reclaimed)?;
        self.reservations.remove(&reservation_id);
        Ok(reclaimed)
    }

    /// Lists all reservations owned by `exec_id` (active and pending release).
    #[must_use]
    pub fn reservations_for_exec(&self, exec_id: ExecId) -> Vec<&LedgerReservation> {
        self.reservations
            .values()
            .filter(|r| r.exec_id == exec_id)
            .collect()
    }

    /// Returns `true` when both active and pending-release buckets match `baseline`.
    pub fn is_zero_leak(&self, baseline: &MemoryBuckets) -> Result<bool, BranchError> {
        Ok(self.active == *baseline && self.pending_release == MemoryBuckets::zero())
    }

    /// Fails closed if any active or pending-release bytes differ from `baseline`.
    pub fn assert_zero_leak(&self, baseline: &MemoryBuckets) -> Result<(), BranchError> {
        if self.is_zero_leak(baseline)? {
            Ok(())
        } else {
            Err(BranchError::InvalidConfig {
                detail: format!(
                    "memory leak check failed: active={:?}, pending_release={:?}, baseline={baseline:?}",
                    self.active, self.pending_release
                ),
            })
        }
    }
}

fn primary_rejection_bucket(request: &MemoryBuckets, unified_memory: bool) -> MemoryBucket {
    let mut candidates = [
        (
            request.transient_workspace_bytes,
            MemoryBucket::TransientWorkspace,
        ),
        (request.cow_mutable_bytes, MemoryBucket::CowMutable),
        (
            request.immutable_prefix_bytes,
            MemoryBucket::ImmutablePrefix,
        ),
        (request.weights_bytes, MemoryBucket::Weights),
    ];
    if unified_memory {
        candidates.sort_by_key(|(bytes, _)| *bytes);
        let best_device = candidates[candidates.len() - 1];
        if request.host_pinned_staging_bytes > best_device.0 {
            return MemoryBucket::HostPinnedStaging;
        }
        return best_device.1;
    }
    candidates.sort_by_key(|(bytes, _)| *bytes);
    candidates[candidates.len() - 1].1
}
