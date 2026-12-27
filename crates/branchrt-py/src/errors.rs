//! Structured error conversion: `BranchError` → stable code + recovery info.
//!
//! The pure-Rust [`StructuredError`] mirrors what the Python
//! `branchrt.BranchError` exception exposes (`.code`, `.suggested_action`,
//! `.retryable`) and what the MCP/CLI/gRPC transports serialize — one
//! taxonomy across every frontend.

use branchrt_core::BranchError;

/// Flat, language-neutral view of a [`BranchError`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuredError {
    /// Stable machine-readable code (snake_case, matches `ErrorCode::as_str`).
    pub code: &'static str,
    /// Human-readable detail (same text as `Display`).
    pub message: String,
    /// Recovery guidance for autonomous callers.
    pub suggested_action: &'static str,
    /// Whether retrying with adjusted parameters can succeed.
    pub retryable: bool,
}

impl From<&BranchError> for StructuredError {
    fn from(e: &BranchError) -> Self {
        Self {
            code: e.code().as_str(),
            message: e.to_string(),
            suggested_action: e.suggested_action(),
            retryable: e.is_retryable(),
        }
    }
}

impl From<BranchError> for StructuredError {
    fn from(e: BranchError) -> Self {
        Self::from(&e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structured_error_carries_code_and_action() {
        let e = BranchError::HandleExpired {
            kind: "state",
            id: 7,
            expected_gen: 1,
            actual_gen: Some(2),
        };
        let s = StructuredError::from(&e);
        assert_eq!(s.code, "handle_expired");
        assert!(s.retryable);
        assert!(s.message.contains("id=7"));
        assert!(!s.suggested_action.is_empty());
    }
}
