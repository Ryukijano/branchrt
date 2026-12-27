//! Deterministic mock [`WorldModelAdapter`] for host-only tests.
//!
//! The mock implements the full adapter contract with configurable memory
//! costs and injectable host-copy/sync faults. Its scores fold the
//! index-keyed candidate RNG into each step so tests can verify that results
//! are identical under any chunk size (Invariant N2) — without CUDA.

use branchrt_core::dtype::{DType, TensorSpec};
use branchrt_core::error::BranchError;
use branchrt_core::ids::ModelId;
use branchrt_core::ledger::MemoryBuckets;
use branchrt_core::policy::{SnapshotMode, StateKind};
use branchrt_core::{
    ActionSpec, AdapterCapabilities, FootprintEstimate, GoalSpec, ObjectiveSpec, OpaqueStateRef,
    RolloutShape, ScoreOutput, StateHandle, StepContext, StepMetrics, WorldModelAdapter,
};

use crate::rng::{candidate_seed, mix64};

/// Lightweight mock state metadata carried through the rollout loop.
#[derive(Debug, Clone, PartialEq)]
pub struct MockMeta {
    /// Candidate index assigned at fork time.
    pub candidate_index: usize,
    /// Steps applied so far.
    pub steps: u64,
    /// Deterministic accumulator folding per-step RNG draws.
    pub accum: u64,
}

/// Configurable, dependency-free mock adapter.
#[derive(Debug)]
pub struct MockAdapter {
    /// Model identifier.
    pub model_id: ModelId,
    /// Capabilities reported to the engine.
    pub capabilities: AdapterCapabilities,
    /// Fixed (chunk-independent) bytes reported by `estimate_footprint`.
    pub fixed_bytes: u64,
    /// Marginal bytes per candidate reported by `estimate_footprint`.
    pub per_candidate_bytes: u64,
    /// Host-copy bytes reported in `StepMetrics` per step (fault injection).
    pub host_copy_bytes_per_step: u64,
    /// Host syncs reported in `StepMetrics` per step (fault injection).
    pub host_sync_ops_per_step_metric: u32,
}

impl MockAdapter {
    /// Builds a benign mock: `ZeroCopySlab`, prefix sharing, no host ops.
    #[must_use]
    pub fn new(fixed_bytes: u64, per_candidate_bytes: u64) -> Self {
        Self {
            model_id: ModelId::new("mock-v0").expect("static model id"),
            capabilities: AdapterCapabilities {
                state_kind: StateKind::KvCachePaged,
                snapshot_mode: SnapshotMode::ZeroCopySlab,
                supports_prefix_share: true,
                supports_cuda_graph: false,
                supports_uncertainty: true,
                max_batch_hint: None,
                host_sync_ops_per_step: 0,
                dtypes: vec![DType::F16, DType::F32],
                action_spec: ActionSpec {
                    dim: 7,
                    layout_tag: "mock_7d".to_string(),
                    embodiment_tag: Some("mock_arm".to_string()),
                    bounds: None,
                    dt_s: Some(0.1),
                },
                latent_layout: TensorSpec::new("mock_latent", DType::F16, vec![256]),
            },
            fixed_bytes,
            per_candidate_bytes,
            host_copy_bytes_per_step: 0,
            host_sync_ops_per_step_metric: 0,
        }
    }
}

impl WorldModelAdapter for MockAdapter {
    type StateMeta = MockMeta;

    fn id(&self) -> &ModelId {
        &self.model_id
    }

    fn capabilities(&self) -> &AdapterCapabilities {
        &self.capabilities
    }

    fn estimate_footprint(&self, req: &RolloutShape) -> FootprintEstimate {
        let mut warnings = Vec::new();
        if req.transfer_policy == branchrt_core::policy::TransferPolicy::DeviceOnly
            && self.capabilities.host_sync_ops_per_step > 0
        {
            warnings.push("host sync ops present under DeviceOnly policy".to_string());
        }
        FootprintEstimate {
            buckets: MemoryBuckets {
                weights_bytes: self.fixed_bytes,
                immutable_prefix_bytes: 0,
                cow_mutable_bytes: self.per_candidate_bytes.saturating_mul(
                    (if req.chunk_size == 0 {
                        req.num_candidates
                    } else {
                        req.chunk_size
                    }) as u64,
                ),
                transient_workspace_bytes: 0,
                host_pinned_staging_bytes: 0,
            },
            fixed_bytes: self.fixed_bytes,
            per_candidate_bytes: self.per_candidate_bytes,
            includes_transient_spike: false,
            warnings,
        }
    }

    fn encode(
        &self,
        _obs_specs: &[TensorSpec],
        _ctx: &StepContext,
    ) -> Result<(OpaqueStateRef, Self::StateMeta), BranchError> {
        Ok((
            OpaqueStateRef {
                state: StateHandle::new(branchrt_core::StateId::new(1), 1),
                snapshot_mode: SnapshotMode::ZeroCopySlab,
                byte_len: self.fixed_bytes,
                frozen: true,
            },
            MockMeta {
                candidate_index: usize::MAX, // root state; replaced by fork_meta
                steps: 0,
                accum: 0,
            },
        ))
    }

    fn fork_meta(
        &self,
        parent: &Self::StateMeta,
        n_branches: usize,
    ) -> Result<Vec<Self::StateMeta>, BranchError> {
        Ok((0..n_branches)
            .map(|i| MockMeta {
                candidate_index: i,
                steps: parent.steps,
                accum: parent.accum,
            })
            .collect())
    }

    fn step_batch(
        &self,
        state_in: &[Self::StateMeta],
        action_spec: &TensorSpec,
        ctx: &StepContext,
    ) -> Result<(Vec<Self::StateMeta>, StepMetrics), BranchError> {
        // Every element of a chunk must share the action embodiment contract.
        if action_spec.shape.len() != 2 {
            return Err(BranchError::ShapeOrStrideMismatch {
                detail: "action batch spec must be [B_chunk, action_dim]".to_string(),
            });
        }
        let out = state_in
            .iter()
            .map(|m| {
                let step_seed = candidate_seed(ctx.seed, m.steps, m.candidate_index as u64);
                MockMeta {
                    candidate_index: m.candidate_index,
                    steps: m.steps + 1,
                    accum: mix64(m.accum ^ step_seed),
                }
            })
            .collect();
        Ok((
            out,
            StepMetrics {
                step_calls: state_in.len() as u64,
                host_copy_bytes: self.host_copy_bytes_per_step,
                host_sync_ops: self.host_sync_ops_per_step_metric,
                duration_ns: state_in.len() as u64,
            },
        ))
    }

    fn score_batch(
        &self,
        states: &[Self::StateMeta],
        _goal: &GoalSpec,
        _objective: &ObjectiveSpec,
    ) -> Result<ScoreOutput, BranchError> {
        let scores_fp32 = states
            .iter()
            .map(|m| {
                // Deterministic score in (0, 1): purely a function of the
                // candidate's accumulated state, independent of chunk order.
                ((m.accum >> 40) as u32 as f32) / ((1u64 << 24) as f32)
            })
            .collect();
        Ok(ScoreOutput {
            scores_fp32,
            uncertainties: Some(states.iter().map(|m| m.steps as f32).collect()),
            tie_break: branchrt_core::policy::TieBreakPolicy::LowestIndex,
        })
    }
}
