//! Capability manifests and reproducible trace events with zero-dependency JSON export.

use std::fmt::Write as _;

use crate::adapter::AdapterCapabilities;
use crate::dtype::{DeviceArch, DeviceSpec};
use crate::ids::{ExecId, ModelId};

/// Schema version emitted by manifests and trace records.
pub const SCHEMA_VERSION: &str = "branchrt.core.v0.1";

/// Device entry advertised in [`CapabilityManifest`].
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceManifest {
    /// Device descriptor.
    pub spec: DeviceSpec,
    /// Configured budget ceiling in bytes, if initialized.
    pub budget_bytes: Option<u64>,
}

/// Standalone kernel entry advertised in [`CapabilityManifest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelManifest {
    /// Canonical kernel name.
    pub name: String,
    /// Implementation track (`cutile-rs`, `cuda-oxide`, `cuda-cpp`, `triton`).
    pub track: String,
    /// Architectures supported by this kernel build.
    pub archs: Vec<DeviceArch>,
    /// Semantic version string.
    pub version: String,
    /// Documented fallback implementation, if any.
    pub fallback: Option<String>,
}

/// Top-level capability discovery payload returned by `discover_capabilities`.
#[derive(Debug, Clone, PartialEq)]
pub struct CapabilityManifest {
    /// Manifest schema version.
    pub schema_version: String,
    /// Visible GPU devices.
    pub devices: Vec<DeviceManifest>,
    /// Registered model adapters.
    pub models: Vec<(ModelId, AdapterCapabilities)>,
    /// Available standalone kernels.
    pub kernels: Vec<KernelManifest>,
    /// Maximum concurrent executions allowed by the runtime.
    pub max_concurrent_execs: usize,
    /// Default host-copy policy (always `false` under `TransferPolicy::DeviceOnly`).
    pub allow_host_copy_default: bool,
}

impl CapabilityManifest {
    /// Serializes this manifest to a deterministic JSON object string without external crates.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::from("{");
        let _ = write!(
            out,
            "\"schema_version\":\"{}\",\"max_concurrent_execs\":{},\"allow_host_copy_default\":{},",
            json_escape(&self.schema_version),
            self.max_concurrent_execs,
            self.allow_host_copy_default
        );

        out.push_str("\"devices\":[");
        for (idx, d) in self.devices.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"id\":{},\"arch\":\"{}\",\"sm\":\"{}\",\"vram_bytes\":{},\"unified_memory\":{},\"nominal_bw_gbs\":",
                d.spec.id,
                json_escape(d.spec.arch.as_str()),
                json_escape(d.spec.arch.sm_tag()),
                d.spec.vram_bytes,
                d.spec.unified_memory
            );
            write_opt_f64(&mut out, d.spec.nominal_bw_gbs);
            out.push_str(",\"budget_bytes\":");
            write_opt_u64(&mut out, d.budget_bytes);
            out.push('}');
        }
        out.push_str("],\"models\":[");

        for (idx, (id, caps)) in self.models.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"id\":\"{}\",\"state_kind\":\"{}\",\"snapshot_mode\":\"{}\",\"supports_prefix_share\":{},\"supports_cuda_graph\":{},\"supports_uncertainty\":{},\"host_sync_ops_per_step\":{},\"action_dim\":{},\"action_layout\":\"{}\",\"dtypes\":[",
                json_escape(id.as_str()),
                json_escape(caps.state_kind.as_str()),
                json_escape(caps.snapshot_mode.as_str()),
                caps.supports_prefix_share,
                caps.supports_cuda_graph,
                caps.supports_uncertainty,
                caps.host_sync_ops_per_step,
                caps.action_spec.dim,
                json_escape(&caps.action_spec.layout_tag)
            );
            for (d_idx, dt) in caps.dtypes.iter().enumerate() {
                if d_idx > 0 {
                    out.push(',');
                }
                let _ = write!(out, "\"{}\"", json_escape(dt.as_str()));
            }
            out.push_str("]}");
        }
        out.push_str("],\"kernels\":[");

        for (idx, k) in self.kernels.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"name\":\"{}\",\"track\":\"{}\",\"version\":\"{}\",\"archs\":[",
                json_escape(&k.name),
                json_escape(&k.track),
                json_escape(&k.version)
            );
            for (a_idx, arch) in k.archs.iter().enumerate() {
                if a_idx > 0 {
                    out.push(',');
                }
                let _ = write!(out, "\"{}\"", json_escape(arch.as_str()));
            }
            out.push_str("],\"fallback\":");
            match &k.fallback {
                Some(fb) => {
                    let _ = write!(out, "\"{}\"", json_escape(fb));
                }
                None => out.push_str("null"),
            }
            out.push('}');
        }
        out.push_str("]}");
        out
    }
}

/// Lifecycle event categories recorded for reproducible execution traces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TraceEventKind {
    /// Immutable root state registered.
    StateCreated,
    /// Hypothetical branches forked from a parent state.
    StateForked,
    /// Rollout execution admitted and started.
    RolloutStarted,
    /// Single candidate chunk finished stepping.
    ChunkCompleted,
    /// Disallowed host-device copy blocked by policy.
    HostCopyBlocked,
    /// Admission rejected due to memory or runtime budget.
    BudgetRejected,
    /// Cooperative cancellation requested.
    CancelRequested,
    /// Reserved bytes reclaimed after event completion.
    SlabReclaimed,
    /// Backend parity/speed comparison finished.
    BackendCompared,
}

impl TraceEventKind {
    /// Canonical snake_case event name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StateCreated => "state_created",
            Self::StateForked => "state_forked",
            Self::RolloutStarted => "rollout_started",
            Self::ChunkCompleted => "chunk_completed",
            Self::HostCopyBlocked => "host_copy_blocked",
            Self::BudgetRejected => "budget_rejected",
            Self::CancelRequested => "cancel_requested",
            Self::SlabReclaimed => "slab_reclaimed",
            Self::BackendCompared => "backend_compared",
        }
    }
}

/// Structured, Gatekeeper-compatible execution trace record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceEvent {
    /// Trace schema version.
    pub schema_version: String,
    /// Event timestamp in Unix epoch milliseconds.
    pub timestamp_unix_ms: u64,
    /// Owning execution ID.
    pub exec_id: ExecId,
    /// Optional model identifier.
    pub model_id: Option<ModelId>,
    /// Optional device architecture tag.
    pub device_arch: Option<DeviceArch>,
    /// Deterministic RNG seed associated with the execution.
    pub seed: Option<u64>,
    /// Lifecycle event category.
    pub kind: TraceEventKind,
    /// Peak accounted bytes observed at event emission.
    pub peak_accounted_bytes: u64,
    /// Cumulative host-device copy bytes observed.
    pub host_copy_bytes: u64,
    /// Cumulative host synchronization operations observed.
    pub host_sync_ops: u32,
    /// Measured duration in nanoseconds.
    pub duration_ns: u64,
    /// Human-readable event detail.
    pub detail: String,
}

impl TraceEvent {
    /// Creates a trace event stamped with [`SCHEMA_VERSION`].
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        timestamp_unix_ms: u64,
        exec_id: ExecId,
        model_id: Option<ModelId>,
        device_arch: Option<DeviceArch>,
        seed: Option<u64>,
        kind: TraceEventKind,
        peak_accounted_bytes: u64,
        host_copy_bytes: u64,
        host_sync_ops: u32,
        duration_ns: u64,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            schema_version: SCHEMA_VERSION.to_string(),
            timestamp_unix_ms,
            exec_id,
            model_id,
            device_arch,
            seed,
            kind,
            peak_accounted_bytes,
            host_copy_bytes,
            host_sync_ops,
            duration_ns,
            detail: detail.into(),
        }
    }

    /// Serializes this event to a deterministic JSON object string without external crates.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::from("{");
        let _ = write!(
            out,
            "\"schema_version\":\"{}\",\"timestamp_unix_ms\":{},\"exec_id\":\"{}\",\"model_id\":",
            json_escape(&self.schema_version),
            self.timestamp_unix_ms,
            json_escape(&self.exec_id.to_string())
        );
        match &self.model_id {
            Some(m) => {
                let _ = write!(out, "\"{}\"", json_escape(m.as_str()));
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"device_arch\":");
        match self.device_arch {
            Some(a) => {
                let _ = write!(out, "\"{}\"", json_escape(a.as_str()));
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"seed\":");
        write_opt_u64(&mut out, self.seed);
        let _ = write!(
            out,
            ",\"kind\":\"{}\",\"peak_accounted_bytes\":{},\"host_copy_bytes\":{},\"host_sync_ops\":{},\"duration_ns\":{},\"detail\":\"{}\"}}",
            json_escape(self.kind.as_str()),
            self.peak_accounted_bytes,
            self.host_copy_bytes,
            self.host_sync_ops,
            self.duration_ns,
            json_escape(&self.detail)
        );
        out
    }
}

/// Escapes a string according to RFC 8259 JSON rules.
#[must_use]
pub fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn write_opt_u64(out: &mut String, val: Option<u64>) {
    match val {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
}

fn write_opt_f64(out: &mut String, val: Option<f64>) {
    match val {
        Some(v) if v.is_finite() => {
            let _ = write!(out, "{v}");
        }
        _ => out.push_str("null"),
    }
}
