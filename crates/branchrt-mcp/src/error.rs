//! Structured, agent-recoverable API error envelope (Blueprint §4.2).
//!
//! Every transport returns `{ code, retryable, suggested_action, details }` —
//! never an opaque string. `code` is the stable `snake_case` identifier shared
//! with `branchrt-core`'s [`ErrorCode`] plus the transport-level
//! `invalid_input` validation code.

use branchrt_core::{BranchError, ErrorCode};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Typed error envelope identical across MCP, CLI, and gRPC.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApiError {
    /// Stable machine-readable code (`snake_case`).
    pub code: String,
    /// Whether retrying with adjusted parameters can succeed.
    pub retryable: bool,
    /// Deterministic recovery guidance for autonomous callers.
    pub suggested_action: String,
    /// Structured detail payload (bucket bytes, ops, ids, etc.).
    pub details: Value,
}

impl ApiError {
    /// Builds a transport-level input-validation error (not retryable).
    #[must_use]
    pub fn invalid_input(detail: impl Into<String>) -> Self {
        Self {
            code: "invalid_input".to_string(),
            retryable: false,
            suggested_action: "Fix the request fields and resubmit".to_string(),
            details: json!({ "detail": detail.into() }),
        }
    }

    /// Maps a core [`ErrorCode`] to its canonical wire string.
    #[must_use]
    pub fn code_str(code: ErrorCode) -> &'static str {
        code.as_str()
    }
}

/// Details serializer for [`BranchError`] variants.
fn error_details(err: &BranchError) -> Value {
    match err {
        BranchError::InsufficientMemoryBudget {
            required_bytes,
            available_bytes,
            suggested_chunk,
            bucket,
            unified_memory,
        } => json!({
            "required_bytes": required_bytes,
            "available_bytes": available_bytes,
            "suggested_chunk": suggested_chunk,
            "bucket": format!("{bucket:?}"),
            "unified_memory": unified_memory,
        }),
        BranchError::UnexpectedHostCopy {
            op,
            bytes,
            max_allowed_bytes,
        } => json!({
            "op": op,
            "bytes": bytes,
            "max_allowed_bytes": max_allowed_bytes,
        }),
        BranchError::SnapshotUnsupported {
            requested,
            supported,
            model_id,
        } => json!({
            "requested": requested.as_str(),
            "supported": supported.as_str(),
            "model_id": model_id.as_str(),
        }),
        BranchError::IncompatibleEmbodiment { expected, found } => {
            json!({ "expected": expected, "found": found })
        }
        BranchError::ShapeOrStrideMismatch { detail } => json!({ "detail": detail }),
        BranchError::BudgetExceeded {
            resource,
            limit,
            actual,
        } => json!({ "resource": resource, "limit": limit, "actual": actual }),
        BranchError::DeterminismCheckFailed { detail } => json!({ "detail": detail }),
        BranchError::HandleExpired {
            kind,
            id,
            expected_gen,
            actual_gen,
        } => json!({
            "kind": kind,
            "id": id,
            "expected_gen": expected_gen,
            "actual_gen": actual_gen,
        }),
        BranchError::Cancelled { exec_id, stage } => {
            json!({ "exec_id": exec_id.to_string(), "stage": stage })
        }
        BranchError::BackendUnavailable { backend, fallback } => {
            json!({ "backend": backend, "fallback": fallback })
        }
        BranchError::InvalidConfig { detail } => json!({ "detail": detail }),
    }
}

impl From<BranchError> for ApiError {
    fn from(err: BranchError) -> Self {
        Self {
            code: err.code().as_str().to_string(),
            retryable: err.is_retryable(),
            suggested_action: err.suggested_action().to_string(),
            details: error_details(&err),
        }
    }
}

impl From<ApiError> for BranchError {
    fn from(err: ApiError) -> Self {
        BranchError::InvalidConfig {
            detail: format!("api error {}: {}", err.code, err.details),
        }
    }
}
