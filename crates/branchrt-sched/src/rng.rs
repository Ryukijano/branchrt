//! Deterministic candidate RNG independent of chunk ordering (Invariant N2).
//!
//! Seeds are derived by hashing `(base_seed, state_step, candidate_index)` with
//! a splitmix64-style finalizer, so the per-candidate stream is a pure function
//! of the candidate index — never of the chunk loop order or chunk size.

/// Splitmix64-style 64-bit avalanche finalizer.
///
/// Deterministic across platforms (all ops are wrapping integer math).
#[must_use]
pub const fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Computes the deterministic candidate seed for `(base_seed, step, index)`.
///
/// The same triple always yields the same seed regardless of which chunk the
/// candidate is evaluated in.
#[must_use]
pub const fn candidate_seed(base_seed: u64, state_step: u64, candidate_index: u64) -> u64 {
    let mut h = base_seed ^ 0x9E37_79B9_7F4A_7C15;
    h = mix64(h ^ state_step.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    h = mix64(h ^ candidate_index.wrapping_mul(0xA24B_AED4_963E_E407));
    mix64(h ^ 0x2545_F491_4F6C_DD1D)
}

/// Counter-based deterministic stream keyed by candidate index.
///
/// Each candidate owns an independent stream so action sampling order is
/// invariant under re-chunking. This is a stateless mapper; callers may
/// instantiate it per candidate without affecting other candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CandidateRng {
    /// Execution base seed.
    pub base_seed: u64,
    /// Candidate index within the full rollout batch.
    pub candidate_index: u64,
}

impl CandidateRng {
    /// Creates a stream for `candidate_index` under `base_seed`.
    #[must_use]
    pub const fn new(base_seed: u64, candidate_index: u64) -> Self {
        Self {
            base_seed,
            candidate_index,
        }
    }

    /// Deterministic seed for this candidate at `state_step`.
    #[must_use]
    pub const fn seed_at(&self, state_step: u64) -> u64 {
        candidate_seed(self.base_seed, state_step, self.candidate_index)
    }

    /// `draw`-th 64-bit value for this candidate at `state_step`.
    ///
    /// `draw` distinguishes multiple samples within one step (e.g., action
    /// dimensions) without coupling to evaluation order.
    #[must_use]
    pub const fn draw(&self, state_step: u64, draw: u64) -> u64 {
        mix64(self.seed_at(state_step) ^ draw.wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }

    /// Uniform `f32` in `[0, 1)` derived deterministically from the top bits.
    #[must_use]
    pub fn draw_f32(&self, state_step: u64, draw: u64) -> f32 {
        const SCALE: f32 = 1.0 / ((1u64 << 24) as f32);
        let bits = (self.draw(state_step, draw) >> 40) as u32 as f32;
        bits * SCALE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_is_index_keyed_not_order_keyed() {
        // The same (base, step, index) triple must always produce the same
        // seed — there is no chunk-position input by construction.
        assert_eq!(candidate_seed(7, 3, 41), candidate_seed(7, 3, 41));
        assert_ne!(candidate_seed(7, 3, 41), candidate_seed(7, 3, 42));
        assert_ne!(candidate_seed(7, 3, 41), candidate_seed(7, 4, 41));
        assert_ne!(candidate_seed(7, 3, 41), candidate_seed(8, 3, 41));
    }

    #[test]
    fn stream_matches_free_function() {
        let rng = CandidateRng::new(99, 5);
        assert_eq!(rng.seed_at(0), candidate_seed(99, 0, 5));
        assert_eq!(rng.seed_at(9), candidate_seed(99, 9, 5));
    }

    #[test]
    fn draw_f32_in_unit_interval() {
        let rng = CandidateRng::new(1, 0);
        for s in 0..64 {
            for d in 0..8 {
                let v = rng.draw_f32(s, d);
                assert!((0.0..1.0).contains(&v), "draw_f32 out of range: {v}");
            }
        }
    }
}
