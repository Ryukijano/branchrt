//! Deterministic trace recording and JSONL export.
//!
//! Wraps [`TraceEvent`] records with a pluggable [`Clock`]. Tests use
//! [`LogicalClock`] (a monotonic counter) so emitted traces are byte-for-byte
//! reproducible; production hosts may inject a wall-clock implementation.

use branchrt_core::{DeviceArch, ExecId, ModelId, TraceEvent, TraceEventKind};

/// Source of timestamps for emitted trace events.
pub trait Clock: Send + Sync {
    /// Current timestamp in Unix epoch milliseconds.
    fn now_unix_ms(&self) -> u64;
}

/// Deterministic monotonic clock for tests and replay.
///
/// Each call returns an incrementing logical millisecond counter starting at
/// `start`, so identical executions produce identical traces.
#[derive(Debug)]
pub struct LogicalClock {
    next: std::sync::atomic::AtomicU64,
}

impl LogicalClock {
    /// Creates a logical clock starting at `start` ms.
    #[must_use]
    pub const fn new(start: u64) -> Self {
        Self {
            next: std::sync::atomic::AtomicU64::new(start),
        }
    }
}

impl Default for LogicalClock {
    fn default() -> Self {
        Self::new(0)
    }
}

impl Clock for LogicalClock {
    fn now_unix_ms(&self) -> u64 {
        self.next.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
    }
}

/// Ordered record of [`TraceEvent`]s for one or more executions.
#[derive(Debug, Default)]
pub struct TraceLog {
    events: Vec<TraceEvent>,
}

impl TraceLog {
    /// Creates an empty log.
    #[must_use]
    pub const fn new() -> Self {
        Self { events: Vec::new() }
    }

    /// Appends a pre-built event.
    pub fn push(&mut self, event: TraceEvent) {
        self.events.push(event);
    }

    /// Emits an event stamped by `clock`.
    #[allow(clippy::too_many_arguments)]
    pub fn emit(
        &mut self,
        clock: &dyn Clock,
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
    ) {
        self.events.push(TraceEvent::new(
            clock.now_unix_ms(),
            exec_id,
            model_id,
            device_arch,
            seed,
            kind,
            peak_accounted_bytes,
            host_copy_bytes,
            host_sync_ops,
            duration_ns,
            detail,
        ));
    }

    /// All recorded events in emission order.
    #[must_use]
    pub fn events(&self) -> &[TraceEvent] {
        &self.events
    }

    /// Events belonging to `exec_id` in emission order.
    pub fn for_exec(&self, exec_id: ExecId) -> impl Iterator<Item = &TraceEvent> {
        self.events.iter().filter(move |e| e.exec_id == exec_id)
    }

    /// Serializes the whole log to deterministic JSONL (one event per line).
    #[must_use]
    pub fn to_jsonl(&self) -> String {
        let mut out = String::new();
        for e in &self.events {
            out.push_str(&e.to_json());
            out.push('\n');
        }
        out
    }

    /// Serializes only `exec_id`'s events to JSONL — the future
    /// `export_trace { exec_id, format: "jsonl" }` backend.
    #[must_use]
    pub fn to_jsonl_for(&self, exec_id: ExecId) -> String {
        let mut out = String::new();
        for e in self.for_exec(exec_id) {
            out.push_str(&e.to_json());
            out.push('\n');
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logical_clock_traces_are_deterministic() {
        let mut a = TraceLog::new();
        let mut b = TraceLog::new();
        for log in [&mut a, &mut b] {
            log.emit(
                &LogicalClock::new(0),
                ExecId::new(1),
                None,
                None,
                Some(42),
                TraceEventKind::RolloutStarted,
                0,
                0,
                0,
                0,
                "start",
            );
        }
        assert_eq!(a.to_jsonl(), b.to_jsonl());
        assert!(a.to_jsonl().contains("\"kind\":\"rollout_started\""));
        assert!(a.to_jsonl().contains("\"seed\":42"));
    }

    #[test]
    fn per_exec_export_filters() {
        let mut log = TraceLog::new();
        let clk = LogicalClock::new(0);
        log.emit(
            &clk,
            ExecId::new(1),
            None,
            None,
            None,
            TraceEventKind::RolloutStarted,
            0,
            0,
            0,
            0,
            "a",
        );
        log.emit(
            &clk,
            ExecId::new(2),
            None,
            None,
            None,
            TraceEventKind::RolloutStarted,
            0,
            0,
            0,
            0,
            "b",
        );
        let one = log.to_jsonl_for(ExecId::new(1));
        assert!(one.contains("\"exec_id\":\"exec-1\""));
        assert!(!one.contains("exec-2"));
    }
}
