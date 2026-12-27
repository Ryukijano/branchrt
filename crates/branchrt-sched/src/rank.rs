//! Deterministic FP32 trajectory ranking with lowest-index tie-breaking
//! (Invariants N1, N3).
//!
//! Scores arrive already accumulated in FP32 by the adapter. Ordering is a
//! total order on `(score desc, candidate_index asc)`; NaN scores sort last so
//! a poisoned candidate can never silently win a tie or corrupt the cutoff.

use branchrt_core::{BranchError, TieBreakPolicy};

/// One entry in a ranked result list.
#[derive(Debug, Clone, PartialEq)]
pub struct RankedCandidate {
    /// Candidate index within the full rollout batch (0-based).
    pub candidate_index: usize,
    /// FP32 score (higher is better).
    pub score_fp32: f32,
    /// Optional calibrated uncertainty `U_i`.
    pub uncertainty: Option<f32>,
}

/// Deterministic total order: better score first, then lowest index.
///
/// NaN is ordered below every real score; two NaNs fall back to index order.
fn cmp_candidates(a: &RankedCandidate, b: &RankedCandidate) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let ord = match (a.score_fp32.is_nan(), b.score_fp32.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater, // a sorts after b
        (false, true) => Ordering::Less,
        (false, false) => b
            .score_fp32
            .partial_cmp(&a.score_fp32)
            .unwrap_or(Ordering::Equal),
    };
    ord.then(a.candidate_index.cmp(&b.candidate_index))
}

/// Selects the top `k` candidates by FP32 score with deterministic ties.
///
/// `scores[i]` is the FP32 score of candidate `i`. `uncertainties`, when
/// present, must have the same length. Returns at most `k` entries sorted by
/// `(score desc, index asc)`, plus the count of candidates tied at the cutoff
/// score (Invariant N3 audit field for `rank_trajectories`).
///
/// # Errors
///
/// Returns [`BranchError::ShapeOrStrideMismatch`] when `uncertainties` length
/// differs from `scores`.
pub fn rank_top_k(
    scores: &[f32],
    uncertainties: Option<&[f32]>,
    top_k: usize,
    _tie_break: TieBreakPolicy, // only LowestIndex exists; kept for API stability
) -> Result<(Vec<RankedCandidate>, usize), BranchError> {
    if let Some(u) = uncertainties {
        if u.len() != scores.len() {
            return Err(BranchError::ShapeOrStrideMismatch {
                detail: format!(
                    "uncertainties len {} != scores len {}",
                    u.len(),
                    scores.len()
                ),
            });
        }
    }

    let mut ranked: Vec<RankedCandidate> = scores
        .iter()
        .enumerate()
        .map(|(i, &s)| RankedCandidate {
            candidate_index: i,
            score_fp32: s,
            uncertainty: uncertainties.map(|u| u[i]),
        })
        .collect();
    ranked.sort_by(cmp_candidates);

    // Count candidates tied with the element at the cutoff (exact bit equality,
    // matching the determinism contract — no epsilon).
    let cutoff = if top_k > 0 && top_k <= ranked.len() {
        Some(ranked[top_k - 1].score_fp32)
    } else {
        None
    };
    let num_tied_at_cutoff = cutoff.map_or(0, |c| {
        ranked
            .iter()
            .filter(|r| r.score_fp32.to_bits() == c.to_bits())
            .count()
    });

    ranked.truncate(top_k);
    Ok((ranked, num_tied_at_cutoff))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descending_order_with_indices() {
        let (top, tied) =
            rank_top_k(&[0.5, 0.9, 0.1], None, 3, TieBreakPolicy::LowestIndex).unwrap();
        let idx: Vec<usize> = top.iter().map(|r| r.candidate_index).collect();
        assert_eq!(idx, vec![1, 0, 2]);
        assert_eq!(tied, 1);
    }

    #[test]
    fn exact_ties_break_lowest_index() {
        // Three-way tie at the cutoff: indices 0,1 must win, index 2 loses.
        let (top, tied) =
            rank_top_k(&[1.0, 1.0, 1.0, 0.5], None, 2, TieBreakPolicy::LowestIndex).unwrap();
        let idx: Vec<usize> = top.iter().map(|r| r.candidate_index).collect();
        assert_eq!(idx, vec![0, 1]);
        assert_eq!(tied, 3);
    }

    #[test]
    fn nan_scores_sort_last() {
        let (top, _) =
            rank_top_k(&[f32::NAN, 0.1, 0.2], None, 2, TieBreakPolicy::LowestIndex).unwrap();
        assert_eq!(top[0].candidate_index, 2);
        assert_eq!(top[1].candidate_index, 1);
    }

    #[test]
    fn mismatched_uncertainty_len_rejected() {
        let err =
            rank_top_k(&[0.1, 0.2], Some(&[0.0]), 1, TieBreakPolicy::LowestIndex).unwrap_err();
        assert_eq!(err.code(), branchrt_core::ErrorCode::ShapeOrStrideMismatch);
    }
}
