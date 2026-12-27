//! Cooperative cancellation tokens sampled at chunk/step boundaries.
//!
//! Cancellation is cooperative: the executor samples the token at every chunk
//! boundary and between rollout steps, sets `StepContext::cancelled` so the
//! adapter can unwind early, then drives ledger reclamation before returning
//! [`BranchError::Cancelled`].

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

/// Cancellation behavior requested by the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CancelMode {
    /// Finish the in-flight chunk, then unwind and reclaim.
    #[default]
    GracefulChunk,
    /// Signal the adapter immediately via `StepContext::cancelled` and stop at
    /// the next step boundary.
    AbortStep,
}

impl CancelMode {
    /// Canonical label for traces.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GracefulChunk => "graceful_chunk",
            Self::AbortStep => "abort_stream",
        }
    }
}

/// Thread-safe cooperative cancellation flag.
///
/// Cloneable and cheap: clones share the same underlying state. Idempotent —
/// calling [`Self::cancel`] repeatedly is a no-op.
#[derive(Debug, Clone)]
pub struct CancellationToken {
    inner: Arc<TokenInner>,
}

/// Internal state: `0` = live, `1` = graceful cancel, `2` = abort cancel.
/// Encoding flag and mode in one atomic word guarantees that the first
/// cancellation wins atomically and observers never see a stale mode.
#[derive(Debug)]
struct TokenInner {
    state: AtomicU8,
}

const STATE_LIVE: u8 = 0;
const STATE_GRACEFUL: u8 = 1;
const STATE_ABORT: u8 = 2;

fn encode(mode: CancelMode) -> u8 {
    match mode {
        CancelMode::GracefulChunk => STATE_GRACEFUL,
        CancelMode::AbortStep => STATE_ABORT,
    }
}

impl CancellationToken {
    /// Creates a fresh, non-cancelled token.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(TokenInner {
                state: AtomicU8::new(STATE_LIVE),
            }),
        }
    }

    /// Signals cancellation. Idempotent: the first call wins and fixes the
    /// mode; later calls cannot downgrade an `AbortStep` to `GracefulChunk`.
    pub fn cancel(&self, mode: CancelMode) {
        let _ = self.inner.state.compare_exchange(
            STATE_LIVE,
            encode(mode),
            Ordering::SeqCst,
            Ordering::SeqCst,
        );
    }

    /// Returns `true` once cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.inner.state.load(Ordering::SeqCst) != STATE_LIVE
    }

    /// Returns the requested [`CancelMode`] (meaningful only when cancelled).
    #[must_use]
    pub fn mode(&self) -> CancelMode {
        match self.inner.state.load(Ordering::SeqCst) {
            STATE_ABORT => CancelMode::AbortStep,
            _ => CancelMode::GracefulChunk,
        }
    }
}

impl Default for CancellationToken {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancel_is_idempotent_and_shared() {
        let t = CancellationToken::new();
        assert!(!t.is_cancelled());
        let c = t.clone();
        t.cancel(CancelMode::AbortStep);
        t.cancel(CancelMode::GracefulChunk); // second call does not downgrade
        assert!(c.is_cancelled());
        assert_eq!(c.mode(), CancelMode::AbortStep);
    }
}
