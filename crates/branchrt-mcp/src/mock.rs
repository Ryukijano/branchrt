//! Deterministic in-process mock backend for schema tests and transport
//! development before the real arena/scheduler lands (v0.2/v0.3).

use std::collections::HashMap;
use std::sync::Mutex;

use crate::error::ApiError;
use crate::service::{
    validate_create_state, validate_execute_rollouts, validate_export_trace,
    validate_trace_out_path, ExecutionService,
};
use crate::tools::*;
use std::path::PathBuf;

/// Deterministic fake `ExecutionService` with in-memory exec/state tables.
pub struct MockExecutionService {
    trace_root: PathBuf,
    execs: Mutex<HashMap<String, ExecStatus>>,
    next_id: Mutex<u64>,
}

impl MockExecutionService {
    /// Creates a mock exporting traces under `trace_root`.
    #[must_use]
    pub fn new(trace_root: PathBuf) -> Self {
        Self {
            trace_root,
            execs: Mutex::new(HashMap::new()),
            next_id: Mutex::new(1),
        }
    }

    fn alloc_id(&self, prefix: &str) -> String {
        let mut n = self.next_id.lock().expect("id counter poisoned");
        let id = format!("{prefix}-{n}");
        *n += 1;
        id
    }
}

impl ExecutionService for MockExecutionService {
    fn discover_capabilities(
        &self,
        _req: DiscoverCapabilitiesRequest,
    ) -> Result<DiscoverCapabilitiesResponse, ApiError> {
        Ok(DiscoverCapabilitiesResponse {
            devices: vec![DeviceInfo {
                id: 0,
                arch: "mock".to_string(),
                sm: "sm_mock".to_string(),
                vram_bytes: 8 * 1024 * 1024 * 1024,
                unified_mem: true,
                nominal_bw_gbs: Some(100.0),
            }],
            models: vec![ModelInfo {
                id: "mock-model".to_string(),
                state_kind: "kv_cache_paged".to_string(),
                snapshot_mode: "zero_copy_slab".to_string(),
                supports_prefix_share: true,
                supports_cuda_graph: false,
                supports_uncertainty: false,
                host_sync_ops_per_step: 0,
                action_dim: 7,
                action_layout: "mock_7d".to_string(),
                dtypes: vec!["f16".to_string(), "f32".to_string()],
            }],
            kernels: vec![],
            limits: RuntimeLimits {
                max_concurrent_execs: 4,
                allow_host_copy: false,
            },
        })
    }

    fn estimate_resources(
        &self,
        req: EstimateResourcesRequest,
    ) -> Result<EstimateResourcesResponse, ApiError> {
        if req.num_candidates == 0 || req.horizon == 0 {
            return Err(ApiError::invalid_input(
                "num_candidates and horizon must be non-zero",
            ));
        }
        let chunk = req.chunk_size.unwrap_or(64).max(1);
        let per_cand = 64 * 1024 * 1024u64;
        let prefix = 128 * 1024 * 1024u64;
        Ok(EstimateResourcesResponse {
            feasible: true,
            bytes: ByteBreakdown {
                weights: 44 * 1024 * 1024,
                prefix,
                cow: u64::from(chunk) * per_cand,
                transient_peak: per_cand,
                host_pinned: 0,
            },
            recommended_chunk: chunk,
            est_step_calls: u64::from(req.num_candidates)
                * u64::from(req.horizon)
                * u64::from(req.action_repeat),
            est_wall_s_range: Some([1.0, 10.0]),
            roofline_class: "memory_bound".to_string(),
            warnings: vec![],
        })
    }

    fn create_state(&self, req: CreateStateRequest) -> Result<CreateStateResponse, ApiError> {
        validate_create_state(&req)?;
        Ok(CreateStateResponse {
            state_id: self.alloc_id("state"),
            generation: 1,
            model_id: req.model_id,
            snapshot_mode: "zero_copy_slab".to_string(),
            bytes_reserved: 128 * 1024 * 1024,
            device: 0,
            frozen: true,
        })
    }

    fn fork_state(&self, req: ForkStateRequest) -> Result<ForkStateResponse, ApiError> {
        if req.num_branches == 0 {
            return Err(ApiError::invalid_input("num_branches must be non-zero"));
        }
        Ok(ForkStateResponse {
            branch_group_id: self.alloc_id("bgroup"),
            branch_ids: (0..req.num_branches)
                .map(|_| BranchRef {
                    id: self.alloc_id("branch"),
                    generation: 1,
                })
                .collect(),
            bytes_delta: 0,
            mode_used: req.memory_policy.as_str().to_string(),
            copy_bytes: 0,
        })
    }

    fn execute_rollouts(
        &self,
        req: ExecuteRolloutsRequest,
    ) -> Result<ExecuteRolloutsResponse, ApiError> {
        validate_execute_rollouts(&req)?;
        let exec_id = self.alloc_id("exec");
        let status = if req.async_mode {
            ExecStatus::Running
        } else {
            ExecStatus::Completed
        };
        self.execs
            .lock()
            .expect("exec table poisoned")
            .insert(exec_id.clone(), status);
        Ok(ExecuteRolloutsResponse {
            exec_id: exec_id.clone(),
            status,
            completed_candidates: if req.async_mode { 0 } else { 8 },
            pruned_candidates: 0,
            peak_bytes: 512 * 1024 * 1024,
            host_copy_bytes: 0,
            wall_s: 1.0,
            result_handle: format!("res-{exec_id}"),
            trace_id: format!("trace-{exec_id}"),
            seed_used: req.seed,
        })
    }

    fn rank_trajectories(
        &self,
        _req: RankTrajectoriesRequest,
    ) -> Result<RankTrajectoriesResponse, ApiError> {
        Ok(RankTrajectoriesResponse {
            ranked: vec![RankedCandidate {
                candidate_idx: 0,
                score_fp32: -0.5,
                uncertainty: None,
                view_scores: None,
                action_seq_ref: None,
            }],
            score_dtype: "fp32".to_string(),
            num_evaluated: 8,
            num_tied_at_cutoff: 0,
        })
    }

    fn profile_execution(
        &self,
        req: ProfileExecutionRequest,
    ) -> Result<ProfileExecutionResponse, ApiError> {
        match (&req.exec_id, &req.target_spec) {
            (Some(_), None) | (None, Some(_)) => {}
            _ => {
                return Err(ApiError::invalid_input(
                    "exactly one of exec_id or target_spec is required",
                ));
            }
        }
        Ok(ProfileExecutionResponse {
            breakdown: ProfileBreakdown {
                dtoh_s: 0.0,
                htod_s: 0.0,
                d2d_s: 0.01,
                kernel_s: 0.9,
                alloc_s: 0.01,
                host_sync_s: 0.0,
            },
            peak_alloc_bytes: 512 * 1024 * 1024,
            peak_resv_bytes: 600 * 1024 * 1024,
            host_sync_ops: 0,
            achieved_bw_gbs: Some(80.0),
            roofline_bound: Some("memory_bound".to_string()),
            artifact_refs: vec![],
        })
    }

    fn compare_backends(
        &self,
        _req: CompareBackendsRequest,
    ) -> Result<CompareBackendsResponse, ApiError> {
        Ok(CompareBackendsResponse {
            passed: true,
            speedup_median: 1.0,
            speedup_p95: 1.0,
            vram_delta_bytes: 0,
            max_abs_diff: 0.0,
            max_rel_diff: 0.0,
            top1_flips: 0,
            elite_overlap: None,
            sanitizer_status: None,
            evidence_ref: "mock://evidence".to_string(),
        })
    }

    fn export_trace(&self, req: ExportTraceRequest) -> Result<ExportTraceResponse, ApiError> {
        validate_export_trace(&req)?;
        if let Some(p) = &req.out_path {
            validate_trace_out_path(&self.trace_root, p)?;
        }
        Ok(ExportTraceResponse {
            artifact_uri: format!(
                "mock://traces/{}",
                req.exec_id.or(req.trace_id).unwrap_or_default()
            ),
            sha256: "0".repeat(64),
            bytes: 0,
            schema_version: "branchrt.core.v0.1".to_string(),
            provenance: Provenance {
                git_rev: "mock".to_string(),
                toolchain: "mock".to_string(),
                cuda_ver: None,
                arch: "mock".to_string(),
                seed: 0,
                model_id: "mock-model".to_string(),
            },
        })
    }

    fn cancel_execution(
        &self,
        req: CancelExecutionRequest,
    ) -> Result<CancelExecutionResponse, ApiError> {
        let mut table = self.execs.lock().expect("exec table poisoned");
        match table.get(&req.exec_id) {
            None => Ok(CancelExecutionResponse {
                exec_id: req.exec_id,
                prior_status: ExecStatus::Failed,
                final_status: CancelOutcome::NotFound,
                freed_bytes_pending: 0,
                freed_bytes_reclaimed: 0,
                wall_s_elapsed: 0.0,
            }),
            Some(ExecStatus::Running | ExecStatus::Queued) => {
                table.insert(req.exec_id.clone(), ExecStatus::Cancelled);
                Ok(CancelExecutionResponse {
                    exec_id: req.exec_id,
                    prior_status: ExecStatus::Running,
                    final_status: CancelOutcome::Cancelled,
                    freed_bytes_pending: 0,
                    freed_bytes_reclaimed: 128 * 1024 * 1024,
                    wall_s_elapsed: 0.5,
                })
            }
            Some(&prior) => Ok(CancelExecutionResponse {
                exec_id: req.exec_id,
                prior_status: prior,
                final_status: CancelOutcome::AlreadyDone,
                freed_bytes_pending: 0,
                freed_bytes_reclaimed: 0,
                wall_s_elapsed: 0.0,
            }),
        }
    }
}
