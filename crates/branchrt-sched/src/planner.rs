//! Chunk-size auto-planner backed by the five-bucket [`MemoryLedger`].
//!
//! The planner asks the adapter for a [`FootprintEstimate`], performs a dry-run
//! admission against the ledger's remaining headroom, and derives the largest
//! feasible chunk size — including the transient workspace spike (e.g. the
//! `+1x KV` cache-fill copy) in the per-candidate marginal cost.

use branchrt_core::{suggest_chunk_size, BranchError};
use branchrt_core::{
    FootprintEstimate, MemoryBuckets, MemoryLedger, RolloutShape, WorldModelAdapter,
};

/// Dry-run resource estimate for a rollout shape (the future
/// `estimate_resources` typed operation).
#[derive(Debug, Clone, PartialEq)]
pub struct ResourceEstimate {
    /// Whether the full `num_candidates` batch fits in one pass.
    pub feasible_in_one_pass: bool,
    /// Raw adapter footprint for one candidate.
    pub per_candidate_footprint: FootprintEstimate,
    /// Recommended chunk size (`num_candidates` when everything fits).
    pub recommended_chunk: usize,
    /// Estimated number of chunks at the recommended size.
    pub estimated_chunks: usize,
    /// Estimated total step calls (`num_candidates * horizon * action_repeat`
    /// chunked aggregate — equal to `num_candidates * horizon` model calls).
    pub estimated_step_calls: u64,
    /// Non-fatal warnings surfaced to the caller.
    pub warnings: Vec<String>,
}

/// Resolved chunk plan used by the executor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkPlan {
    /// Candidates evaluated per chunk.
    pub chunk_size: usize,
    /// Total candidate count.
    pub num_candidates: usize,
    /// Number of chunks (`ceil(num_candidates / chunk_size)`).
    pub num_chunks: usize,
}

impl ChunkPlan {
    /// Returns the `(start, end)` candidate-index range of chunk `i`.
    ///
    /// The final chunk may be short. Returns `None` for `i >= num_chunks`.
    #[must_use]
    pub fn chunk_range(&self, i: usize) -> Option<(usize, usize)> {
        if i >= self.num_chunks || self.chunk_size == 0 {
            return None;
        }
        let start = i * self.chunk_size;
        let end = (start + self.chunk_size).min(self.num_candidates);
        Some((start, end))
    }
}

/// Asks the adapter for a footprint estimate and derives the recommended chunk.
///
/// `req` may carry `chunk_size == 0` (auto-plan): the footprint request sent to
/// the adapter always uses `chunk_size == num_candidates` so
/// `per_candidate_bytes` is estimated against the worst-case batch.
///
/// # Errors
///
/// Returns [`BranchError::InsufficientMemoryBudget`] when even a single
/// candidate cannot be admitted (`suggest_chunk_size` yields `None`), and
/// [`BranchError::InvalidConfig`] when `num_candidates == 0` or
/// `per_candidate_bytes == 0` while candidates were requested.
pub fn plan_chunks<A: WorldModelAdapter>(
    adapter: &A,
    ledger: &MemoryLedger,
    req: &RolloutShape,
) -> Result<(ResourceEstimate, ChunkPlan), BranchError> {
    if req.num_candidates == 0 {
        return Err(BranchError::InvalidConfig {
            detail: "num_candidates must be >= 1".to_string(),
        });
    }
    if req.horizon == 0 {
        return Err(BranchError::InvalidConfig {
            detail: "horizon must be >= 1".to_string(),
        });
    }
    req.precision.validate()?;

    // Estimate against the worst-case (full-batch) chunk so the transient
    // spike is modeled at its largest.
    let mut est_req = req.clone();
    est_req.chunk_size = req.num_candidates;
    let footprint = adapter.estimate_footprint(&est_req);

    if footprint.per_candidate_bytes == 0 {
        return Err(BranchError::InvalidConfig {
            detail: "adapter reported per_candidate_bytes == 0; cannot derive chunk size"
                .to_string(),
        });
    }

    let unified = ledger.config().unified_memory;
    let available = ledger.available_bytes()?;
    let fixed = footprint.fixed_accounted(unified)?;
    let hint_cap = adapter.capabilities().max_batch_hint;

    let suggested = suggest_chunk_size(
        available,
        fixed,
        footprint.per_candidate_bytes,
        req.num_candidates,
    )
    .and_then(|c| hint_cap.map_or(Some(c), |h| Some(c.min(h))));

    let chunk_size = match suggested {
        Some(c) => c,
        None => {
            // Reproduce the typed admission error so callers get the same
            // structured contract a failed ledger.reserve would yield.
            let probe = MemoryBuckets {
                weights_bytes: footprint.buckets.weights_bytes,
                immutable_prefix_bytes: footprint.buckets.immutable_prefix_bytes,
                cow_mutable_bytes: footprint.per_candidate_bytes,
                transient_workspace_bytes: 0,
                host_pinned_staging_bytes: footprint.buckets.host_pinned_staging_bytes,
            };
            ledger.check_admission(
                &probe,
                Some(footprint.per_candidate_bytes),
                Some(req.num_candidates),
            )?;
            // Unreachable unless accounting raced; fail closed anyway.
            return Err(BranchError::InsufficientMemoryBudget {
                required_bytes: fixed.saturating_add(footprint.per_candidate_bytes),
                available_bytes: available,
                suggested_chunk: None,
                bucket: branchrt_core::MemoryBucket::CowMutable,
                unified_memory: unified,
            });
        }
    };

    let num_chunks = req.num_candidates.div_ceil(chunk_size);
    let plan = ChunkPlan {
        chunk_size,
        num_candidates: req.num_candidates,
        num_chunks,
    };

    let mut warnings = footprint.warnings.clone();
    if footprint.includes_transient_spike {
        warnings.push("per_candidate_bytes includes transient cache-fill spike".to_string());
    }
    if adapter.capabilities().host_sync_ops_per_step > 0 {
        warnings.push(format!(
            "adapter declares {} host sync ops per step",
            adapter.capabilities().host_sync_ops_per_step
        ));
    }

    let estimate = ResourceEstimate {
        feasible_in_one_pass: chunk_size >= req.num_candidates,
        per_candidate_footprint: footprint,
        recommended_chunk: chunk_size,
        estimated_chunks: num_chunks,
        estimated_step_calls: (req.num_candidates as u64)
            .checked_mul(req.horizon as u64)
            .ok_or_else(|| BranchError::InvalidConfig {
                detail: "estimated step-call count overflow".to_string(),
            })?,
        warnings,
    };

    Ok((estimate, plan))
}

/// Helper: accounted bytes for a footprint's fixed (chunk-independent) portion.
///
/// Defined on [`FootprintEstimate`] values locally to keep core untouched.
pub trait FootprintAccounting {
    /// Fixed bytes charged to the primary ceiling under `unified_memory`.
    fn fixed_accounted(&self, unified_memory: bool) -> Result<u64, BranchError>;
}

impl FootprintAccounting for FootprintEstimate {
    fn fixed_accounted(&self, unified_memory: bool) -> Result<u64, BranchError> {
        // Prefer the adapter-declared fixed_bytes, then fall back to the
        // bucket-derived fixed sum — whichever is larger is the honest bound.
        let bucket_fixed = self.buckets.fixed_accounted_bytes(unified_memory)?;
        Ok(bucket_fixed.max(self.fixed_bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::MockAdapter;
    use branchrt_core::{DeviceArch, MemoryLedgerConfig, PrecisionPolicy, TransferPolicy};

    fn ledger(budget: u64) -> MemoryLedger {
        MemoryLedger::new(MemoryLedgerConfig::new(DeviceArch::H200Sm90, budget, 0, None).unwrap())
    }

    fn shape(n: usize) -> RolloutShape {
        RolloutShape {
            num_candidates: n,
            chunk_size: 0,
            horizon: 5,
            action_repeat: 1,
            precision: PrecisionPolicy::with_fp32_accum(branchrt_core::DType::F16),
            transfer_policy: TransferPolicy::DeviceOnly,
        }
    }

    #[test]
    fn suggested_chunk_respects_budget() {
        // fixed 100 B, 10 B/candidate, budget 410 B -> 31 candidates fit.
        let adapter = MockAdapter::new(100, 10);
        let (est, plan) = plan_chunks(&adapter, &ledger(410), &shape(100)).unwrap();
        assert_eq!(plan.chunk_size, 31);
        assert_eq!(plan.num_chunks, 4);
        assert_eq!(est.recommended_chunk, 31);
        assert!(!est.feasible_in_one_pass);
        assert_eq!(est.estimated_step_calls, 500);
    }

    #[test]
    fn full_batch_fits_in_one_pass() {
        let adapter = MockAdapter::new(0, 1);
        let (est, plan) = plan_chunks(&adapter, &ledger(1_000), &shape(64)).unwrap();
        assert_eq!(plan.chunk_size, 64);
        assert_eq!(plan.num_chunks, 1);
        assert!(est.feasible_in_one_pass);
    }

    #[test]
    fn max_batch_hint_caps_chunk() {
        let mut adapter = MockAdapter::new(0, 1);
        adapter.capabilities.max_batch_hint = Some(16);
        let (_est, plan) = plan_chunks(&adapter, &ledger(1_000_000), &shape(64)).unwrap();
        assert_eq!(plan.chunk_size, 16);
        assert_eq!(plan.num_chunks, 4);
    }

    #[test]
    fn zero_headroom_is_typed_error() {
        let adapter = MockAdapter::new(1_000, 100);
        let err = plan_chunks(&adapter, &ledger(500), &shape(8)).unwrap_err();
        assert_eq!(
            err.code(),
            branchrt_core::ErrorCode::InsufficientMemoryBudget
        );
    }

    #[test]
    fn chunk_ranges_cover_all_candidates() {
        let plan = ChunkPlan {
            chunk_size: 31,
            num_candidates: 100,
            num_chunks: 4,
        };
        let mut seen = 0usize;
        for i in 0..plan.num_chunks {
            let (s, e) = plan.chunk_range(i).unwrap();
            assert_eq!(s, seen);
            seen = e;
        }
        assert_eq!(seen, 100);
        assert_eq!(plan.chunk_range(4), None);
    }
}
