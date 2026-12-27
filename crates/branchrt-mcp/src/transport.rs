//! Transport seams — MCP / CLI / gRPC all dispatch the same typed schema.
//!
//! This slice ships the dispatch contract and feature-gated marker entry
//! points only; the networked servers land behind these seams in v0.3.

use serde_json::Value;

use crate::error::ApiError;
use crate::tools::TOOL_NAMES;

/// Transport identifiers (parity-tested against proto + feature flags).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransportKind {
    /// Model Context Protocol (stdio / Streamable HTTP).
    Mcp,
    /// Command-line frontend.
    Cli,
    /// Tonic gRPC (`branchrt.v1.ExecutionService`).
    Grpc,
}

impl TransportKind {
    /// Canonical lowercase tag.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mcp => "mcp",
            Self::Cli => "cli",
            Self::Grpc => "grpc",
        }
    }

    /// All transports that must expose the identical 10-tool schema.
    pub const ALL: [TransportKind; 3] = [Self::Mcp, Self::Cli, Self::Grpc];
}

/// Untyped transport envelope — the only stringly boundary. Each transport
/// validates `payload` into the typed request struct for `tool`, calls
/// [`crate::service::ExecutionService`], and re-serializes the typed response
/// (or [`ApiError`]) back out. No transport-specific request types exist.
#[derive(Debug, Clone, PartialEq)]
pub struct TransportEnvelope {
    /// One of [`TOOL_NAMES`].
    pub tool: String,
    /// Raw JSON payload (validated against the tool's request schema).
    pub payload: Value,
}

impl TransportEnvelope {
    /// Builds an envelope, rejecting unknown tool names up front.
    pub fn new(tool: impl Into<String>, payload: Value) -> Result<Self, ApiError> {
        let tool = tool.into();
        if !TOOL_NAMES.contains(&tool.as_str()) {
            return Err(ApiError::invalid_input(format!(
                "unknown tool {tool:?}; expected one of {TOOL_NAMES:?}"
            )));
        }
        Ok(Self { tool, payload })
    }
}

/// True when the `cli` transport frontend is compiled in.
#[must_use]
pub const fn cli_enabled() -> bool {
    cfg!(feature = "cli")
}

/// True when the `mcp` transport frontend is compiled in.
#[must_use]
pub const fn mcp_enabled() -> bool {
    cfg!(feature = "mcp")
}

/// True when the `grpc` transport frontend is compiled in.
#[must_use]
pub const fn grpc_enabled() -> bool {
    cfg!(feature = "grpc")
}
