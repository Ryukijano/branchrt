//! BranchRT typed agent-native control plane (Blueprint §4).
//!
//! One strongly typed [`ExecutionService`] contract with 10 tools, shared
//! verbatim by the MCP, CLI, and Tonic gRPC frontends. This slice ships the
//! schema, structured error taxonomy, validation (including trace path
//! traversal rejection), a deterministic mock backend, and transport seams.
//! Networked servers land in v0.3 behind the same types.

pub mod dispatch;
pub mod error;
pub mod mock;
pub mod scheduler_service;
pub mod service;
pub mod tools;
pub mod transport;
pub mod wire;

pub use dispatch::{dispatch_envelope, handle_jsonrpc_line, tool_catalog_json};
pub use error::ApiError;
pub use mock::MockExecutionService;
pub use scheduler_service::SchedulerExecutionService;
pub use service::{
    validate_create_state, validate_execute_rollouts, validate_export_trace,
    validate_trace_out_path, ExecutionService,
};
pub use transport::{TransportEnvelope, TransportKind};
pub use wire::{Budget, MemoryPolicy, Precision, Retention, TransferPolicySpec};
