//! In-process [`ExecutionService`] trait — the single typed contract all
//! three transports (MCP, CLI, gRPC) delegate to (Blueprint §4).
//!
//! This slice implements the schema, validation, and a mock backend only;
//! real GPU admission lives behind the same trait in later phases.

use std::path::{Component, Path, PathBuf};

use crate::error::ApiError;
use crate::tools::{
    CancelExecutionRequest, CancelExecutionResponse, CompareBackendsRequest,
    CompareBackendsResponse, CreateStateRequest, CreateStateResponse, DiscoverCapabilitiesRequest,
    DiscoverCapabilitiesResponse, EstimateResourcesRequest, EstimateResourcesResponse,
    ExecuteRolloutsRequest, ExecuteRolloutsResponse, ExportTraceRequest, ExportTraceResponse,
    ForkStateRequest, ForkStateResponse, ProfileExecutionRequest, ProfileExecutionResponse,
    RankTrajectoriesRequest, RankTrajectoriesResponse,
};

/// The single typed control-plane contract. All 10 tools are infallible at the
/// transport level — failures return [`ApiError`].
pub trait ExecutionService: Send + Sync {
    /// Lists devices, model adapters, kernels, and runtime limits.
    ///
    /// # Errors
    /// Read-only; errors only on backend unavailability.
    fn discover_capabilities(
        &self,
        req: DiscoverCapabilitiesRequest,
    ) -> Result<DiscoverCapabilitiesResponse, ApiError>;

    /// Mandatory dry-run resource planner before any GPU admission.
    ///
    /// # Errors
    /// Returns `invalid_input` on inconsistent request fields.
    fn estimate_resources(
        &self,
        req: EstimateResourcesRequest,
    ) -> Result<EstimateResourcesResponse, ApiError>;

    /// Encodes or registers a frozen world state in the arena.
    ///
    /// # Errors
    /// `invalid_input` if neither/both of `observation_ref`/`latent_ref` are
    /// set; `insufficient_memory_budget` on oversized payloads.
    fn create_state(&self, req: CreateStateRequest) -> Result<CreateStateResponse, ApiError>;

    /// Forks a frozen state into branches (CoW where supported).
    ///
    /// # Errors
    /// `handle_expired` on stale parent; `snapshot_unsupported` on mode mismatch.
    fn fork_state(&self, req: ForkStateRequest) -> Result<ForkStateResponse, ApiError>;

    /// Runs chunked candidate rollouts under hard caller budgets.
    ///
    /// # Errors
    /// `invalid_input` on contradictory fields; `budget_exceeded` /
    /// `unexpected_host_copy` on policy violation; `handle_expired` on stale state.
    fn execute_rollouts(
        &self,
        req: ExecuteRolloutsRequest,
    ) -> Result<ExecuteRolloutsResponse, ApiError>;

    /// Deterministically ranks finished trajectories in FP32.
    ///
    /// # Errors
    /// `handle_expired` on unknown `result_handle`.
    fn rank_trajectories(
        &self,
        req: RankTrajectoriesRequest,
    ) -> Result<RankTrajectoriesResponse, ApiError>;

    /// Profiles an execution or inline target spec.
    ///
    /// # Errors
    /// `invalid_input` if neither/both of `exec_id`/`target_spec` are set.
    fn profile_execution(
        &self,
        req: ProfileExecutionRequest,
    ) -> Result<ProfileExecutionResponse, ApiError>;

    /// Invariant-first backend comparison (same seed + fixed actions).
    ///
    /// # Errors
    /// `determinism_check_failed` / `backend_unavailable` as appropriate.
    fn compare_backends(
        &self,
        req: CompareBackendsRequest,
    ) -> Result<CompareBackendsResponse, ApiError>;

    /// Exports a trace artifact inside the configured trace root.
    ///
    /// # Errors
    /// `invalid_input` on path traversal or missing exec/trace id.
    fn export_trace(&self, req: ExportTraceRequest) -> Result<ExportTraceResponse, ApiError>;

    /// Cooperatively cancels an execution (idempotent).
    ///
    /// # Errors
    /// Never fails on unknown ids — returns `final_status: not_found`.
    fn cancel_execution(
        &self,
        req: CancelExecutionRequest,
    ) -> Result<CancelExecutionResponse, ApiError>;
}

// ---------------------------------------------------------------------------
// Shared request validation (transport-independent)
// ---------------------------------------------------------------------------

/// Validates `create_state` exclusivity: exactly one of
/// `observation_ref`/`latent_ref` must be set.
pub fn validate_create_state(req: &CreateStateRequest) -> Result<(), ApiError> {
    match (&req.observation_ref, &req.latent_ref) {
        (Some(_), None) | (None, Some(_)) => {}
        _ => {
            return Err(ApiError::invalid_input(
                "exactly one of observation_ref or latent_ref is required",
            ));
        }
    }
    crate::wire::parse_model_id(&req.model_id).map_err(ApiError::from)?;
    Ok(())
}

/// Validates `execute_rollouts`: exactly one state source, exactly one action
/// source, non-zero horizon.
pub fn validate_execute_rollouts(req: &ExecuteRolloutsRequest) -> Result<(), ApiError> {
    match (&req.state_id, &req.branch_group_id) {
        (Some(_), None) | (None, Some(_)) => {}
        _ => {
            return Err(ApiError::invalid_input(
                "exactly one of state_id or branch_group_id is required",
            ));
        }
    }
    match (&req.action_spec_ref, &req.inline_actions) {
        (Some(_), None) | (None, Some(_)) => {}
        _ => {
            return Err(ApiError::invalid_input(
                "exactly one of action_spec_ref or inline_actions is required",
            ));
        }
    }
    if req.horizon == 0 || req.action_repeat == 0 {
        return Err(ApiError::invalid_input(
            "horizon and action_repeat must be non-zero",
        ));
    }
    Ok(())
}

/// Validates `export_trace` exclusivity.
pub fn validate_export_trace(req: &ExportTraceRequest) -> Result<(), ApiError> {
    match (&req.exec_id, &req.trace_id) {
        (Some(_), None) | (None, Some(_)) => {}
        _ => {
            return Err(ApiError::invalid_input(
                "exactly one of exec_id or trace_id is required",
            ));
        }
    }
    Ok(())
}

/// Validates that `out_path` resolves strictly inside `trace_root`.
///
/// Rejects absolute paths, `..`/`~` traversal, and any normalized path that
/// escapes the root. Returns the resolved absolute path on success.
pub fn validate_trace_out_path(trace_root: &Path, out_path: &str) -> Result<PathBuf, ApiError> {
    if out_path.trim().is_empty() {
        return Err(ApiError::invalid_input("out_path must not be empty"));
    }
    let rel = Path::new(out_path);
    if rel.is_absolute()
        || out_path.starts_with('~')
        || out_path.contains(':')
        || out_path.contains('\\')
    {
        // `:` rejects drive letters (`C:`) and URI schemes even on platforms
        // where `C:/x` parses as a relative path; `\\` rejects Windows-style
        // separators so `..\` traversal can't slip through on Unix parsers.
        return Err(ApiError::invalid_input(
            "out_path must be relative to the trace root",
        ));
    }
    for comp in rel.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            // ParentDir / RootDir / Prefix (Windows `C:`) all escape the root.
            _ => {
                return Err(ApiError::invalid_input(
                    "out_path must not contain '..' or drive/root components",
                ));
            }
        }
    }
    let joined = trace_root.join(rel);
    // Lexical normalization is sufficient here: the export layer creates the
    // file inside the root; symlink escape is a deployment concern documented
    // in §4.3 (loopback binds only).
    let root_norm = trace_root
        .canonicalize()
        .unwrap_or_else(|_| trace_root.to_path_buf());
    let joined_norm = normalize_lexically(&joined);
    if !joined_norm.starts_with(&root_norm) && !joined_norm.starts_with(trace_root) {
        return Err(ApiError::invalid_input(
            "out_path escapes the configured trace root",
        ));
    }
    Ok(joined_norm)
}

/// Removes `.` components and resolves `..` lexically.
fn normalize_lexically(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}
