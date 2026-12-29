//! Stage 2B Population-Level Conformal Branch-and-Verify.
//!
//! Implements uniform branch-set conformal calibration over exchangeable
//! calibration branch sets $\mathcal{B}_j$:
//!
//! $$S_j = \max_{i \in \mathcal{B}_j} \frac{|J_{ji}^{\text{ref}} - \hat{J}_{ji}|}{u_{ji} + \eta}$$
//!
//! and the finite-sample conformal quantile
//! $\hat{q}_{1-\alpha} = \operatorname{Quantile}(\lceil (n + 1)(1 - \alpha) \rceil / n;\; \{S_1, \dots, S_n, +\infty\})$.
//!
//! At verification time, candidates receive simultaneous error envelopes
//! $[\hat{J}_i - \hat{q}_{1-\alpha}(u_i + \eta),\; \hat{J}_i + \hat{q}_{1-\alpha}(u_i + \eta)]$,
//! allowing strictly dominated branches to be pruned without false negatives
//! whenever the branch set is covered, while strictly separating numerical
//! parity metrics from planning decision metrics.

use branchrt_core::{BranchError, TieBreakPolicy};

use crate::rank::rank_top_k;

/// One calibration branch set $\mathcal{B}_j$ pairing approximate scores,
/// reference scores, and optional per-candidate uncertainty scales.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibrationSet<'a> {
    /// Approximate candidate scores $\hat{J}_{ji}$ in FP32.
    pub approx_scores: &'a [f32],
    /// Reference candidate scores $J_{ji}^{\text{ref}}$ in FP32.
    pub ref_scores: &'a [f32],
    /// Optional non-negative per-candidate uncertainty scales $u_{ji}$.
    /// When `None`, $u_{ji} = 0.0$ is used (stabilized by $\eta > 0$).
    pub uncertainties: Option<&'a [f32]>,
}

/// Action assigned to a candidate by Conformal Branch-and-Verify.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PruneAction {
    /// Guaranteed inside the top-`k` envelope (`lower_bound >= incumbent_lower_bound`).
    Keep,
    /// Strictly dominated even in the worst case (`upper_bound < incumbent_lower_bound`).
    Prune,
    /// Interval straddles `incumbent_lower_bound` (or bounds are infinite); escalate to exact verification.
    EscalateVerify,
}

/// Simultaneous conformal error envelope and pruning decision for one candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CandidateEnvelope {
    /// 0-based index of the candidate within the branch set.
    pub candidate_index: usize,
    /// Original approximate FP32 score $\hat{J}_i$.
    pub approx_score: f32,
    /// Conformal lower bound $\hat{J}_i - \hat{q}_{1-\alpha}(u_i + \eta)$.
    pub lower_bound: f64,
    /// Conformal upper bound $\hat{J}_i + \hat{q}_{1-\alpha}(u_i + \eta)$.
    pub upper_bound: f64,
    /// Envelope half-width $\hat{q}_{1-\alpha}(u_i + \eta)$.
    pub half_width: f64,
    /// Branch-and-Verify decision for this candidate.
    pub action: PruneAction,
}

/// Summary of Conformal Branch-and-Verify over a candidate branch set.
#[derive(Debug, Clone, PartialEq)]
pub struct BranchVerifySummary {
    /// Per-candidate envelopes in input candidate order.
    pub envelopes: Vec<CandidateEnvelope>,
    /// `top_k`-th largest finite lower bound (`-inf` when bounds are infinite).
    pub incumbent_lower_bound: f64,
    /// Number of candidates marked [`PruneAction::Prune`].
    pub pruned_count: usize,
    /// Number of candidates marked [`PruneAction::Keep`].
    pub kept_count: usize,
    /// Number of candidates marked [`PruneAction::EscalateVerify`].
    pub escalated_count: usize,
}

/// Numerical parity metrics comparing approximate scores against reference scores.
///
/// Strictly separated from [`DecisionMetrics`] — numerical deltas must never
/// be conflated with planning outcome invariance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NumericalMetrics {
    /// Maximum absolute score difference $\max_i |J_i^{\text{ref}} - \hat{J}_i|$.
    pub max_abs_diff: f64,
    /// Mean absolute score difference $\frac{1}{m}\sum_i |J_i^{\text{ref}} - \hat{J}_i|$.
    pub mean_abs_diff: f64,
    /// Maximum relative score difference $\max_i |J_i^{\text{ref}} - \hat{J}_i| / |J_i^{\text{ref}}|$
    /// (`0.0` where both are `0.0`, `+inf` where `ref == 0.0` and `approx != 0.0`).
    pub max_rel_diff: f64,
}

/// Decision / planning metrics comparing approximate and reference top-`k` selections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecisionMetrics {
    /// `0` if top-1 index matches using lowest-index tie-breaking, else `1`.
    pub top1_flips: usize,
    /// Effective top-`k` cutoff (clamped to candidate count).
    pub top_k: usize,
    /// Size of intersection between approximate and reference top-`k` candidate indices.
    pub elite_overlap: usize,
    /// `true` iff every candidate `i` satisfies `lower_bound <= ref_i <= upper_bound`.
    pub empirical_set_covered: bool,
    /// Count of candidates marked [`PruneAction::Prune`] that belonged to true `ref` top-`k`.
    /// Must be `0` whenever `empirical_set_covered` is `true`.
    pub pruned_false_negatives: usize,
}

/// Population-level finite-sample conformal calibrator.
#[derive(Debug, Clone, PartialEq)]
pub struct ConformalCalibrator {
    alpha: f64,
    eta: f64,
    q_hat: f64,
    num_sets: usize,
    scores: Vec<f64>,
}

fn validate_eta(eta: f32) -> Result<f64, BranchError> {
    if !eta.is_finite() || eta <= 0.0 {
        return Err(BranchError::InvalidConfig {
            detail: format!("eta must be finite and > 0.0, got {eta}"),
        });
    }
    Ok(f64::from(eta))
}

fn validate_scores(scores: &[f32], label: &str) -> Result<(), BranchError> {
    if scores.is_empty() {
        return Err(BranchError::InvalidConfig {
            detail: format!("{label} must be non-empty"),
        });
    }
    for (i, &score) in scores.iter().enumerate() {
        if !score.is_finite() {
            return Err(BranchError::InvalidConfig {
                detail: format!("{label}[{i}] must be finite, got {score}"),
            });
        }
    }
    Ok(())
}

fn validate_pair_lengths(
    approx_len: usize,
    other_len: usize,
    other_label: &str,
) -> Result<(), BranchError> {
    if other_len != approx_len {
        return Err(BranchError::ShapeOrStrideMismatch {
            detail: format!("{other_label} len {other_len} != approx_scores len {approx_len}"),
        });
    }
    Ok(())
}

fn validate_uncertainties(
    uncertainties: Option<&[f32]>,
    expected_len: usize,
) -> Result<(), BranchError> {
    if let Some(u) = uncertainties {
        validate_pair_lengths(expected_len, u.len(), "uncertainties")?;
        for (i, &u_i) in u.iter().enumerate() {
            if !u_i.is_finite() || u_i < 0.0 {
                return Err(BranchError::InvalidConfig {
                    detail: format!("uncertainties[{i}] must be finite and >= 0.0, got {u_i}"),
                });
            }
        }
    }
    Ok(())
}

/// Computes the population-level nonconformity score for a calibration branch set $\mathcal{B}_j$:
///
/// $$S_j = \max_{i \in \mathcal{B}_j} \frac{|J_{ji}^{\text{ref}} - \hat{J}_{ji}|}{u_{ji} + \eta}$$
///
/// All arithmetic runs in `f64` for numerical stability.
///
/// # Errors
///
/// Returns [`BranchError::InvalidConfig`] when `eta` is non-finite or `<= 0.0`,
/// `approx_scores` is empty, any score is non-finite, or any uncertainty is
/// non-finite or negative. Returns [`BranchError::ShapeOrStrideMismatch`] when
/// `ref_scores` or `uncertainties` length differs from `approx_scores`.
pub fn branch_set_nonconformity(set: CalibrationSet<'_>, eta: f32) -> Result<f64, BranchError> {
    let eta_f64 = validate_eta(eta)?;
    validate_scores(set.approx_scores, "approx_scores")?;
    validate_pair_lengths(set.approx_scores.len(), set.ref_scores.len(), "ref_scores")?;
    validate_scores(set.ref_scores, "ref_scores")?;
    validate_uncertainties(set.uncertainties, set.approx_scores.len())?;

    let mut max_score = 0.0_f64;
    for (i, (&approx, &ref_score)) in set
        .approx_scores
        .iter()
        .zip(set.ref_scores.iter())
        .enumerate()
    {
        let u_i = set.uncertainties.map_or(0.0_f64, |u| f64::from(u[i]));
        let abs_diff = (f64::from(ref_score) - f64::from(approx)).abs();
        let score = abs_diff / (u_i + eta_f64);
        if score > max_score {
            max_score = score;
        }
    }
    Ok(max_score)
}

impl ConformalCalibrator {
    /// Fits a population-level conformal calibrator over exchangeable calibration sets.
    ///
    /// Computes $S_j$ for each set, sorts them ascending, and computes
    /// `rank_1based = ((n + 1) as f64 * (1.0 - alpha)).ceil() as usize`.
    /// When `rank_1based > n`, `q_hat` is set to `f64::INFINITY` so runtime
    /// verification fails conservative and escalates all candidates.
    ///
    /// # Errors
    ///
    /// Fails closed with [`BranchError::InvalidConfig`] when `alpha` is not
    /// strictly inside `(0.0, 1.0)`, `eta` is invalid, `sets` is empty, or any
    /// calibration set fails validation; or [`BranchError::ShapeOrStrideMismatch`]
    /// on mismatched slice lengths inside any calibration set.
    pub fn calibrate(
        sets: &[CalibrationSet<'_>],
        alpha: f64,
        eta: f32,
    ) -> Result<Self, BranchError> {
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(BranchError::InvalidConfig {
                detail: format!("alpha must be finite and in (0.0, 1.0), got {alpha}"),
            });
        }
        let eta_f64 = validate_eta(eta)?;
        if sets.is_empty() {
            return Err(BranchError::InvalidConfig {
                detail: "calibration sets must be non-empty".to_string(),
            });
        }

        let mut scores = Vec::with_capacity(sets.len());
        for &set in sets {
            scores.push(branch_set_nonconformity(set, eta)?);
        }
        scores.sort_by(f64::total_cmp);

        let n = scores.len();
        let rank_1based = ((n + 1) as f64 * (1.0 - alpha)).ceil() as usize;
        let q_hat = if rank_1based > n {
            f64::INFINITY
        } else {
            scores[rank_1based.saturating_sub(1)]
        };

        Ok(Self {
            alpha,
            eta: eta_f64,
            q_hat,
            num_sets: n,
            scores,
        })
    }

    /// Configured miscoverage level $\alpha \in (0, 1)$.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Configured denominator stabilizer $\eta > 0$.
    #[must_use]
    pub const fn eta(&self) -> f64 {
        self.eta
    }

    /// Calibrated finite-sample conformal quantile $\hat{q}_{1-\alpha}$.
    #[must_use]
    pub const fn q_hat(&self) -> f64 {
        self.q_hat
    }

    /// Number of calibration branch sets $n$.
    #[must_use]
    pub const fn num_sets(&self) -> usize {
        self.num_sets
    }

    /// Returns `true` when the calibrated quantile is infinite (too few sets for $\alpha$).
    #[must_use]
    pub const fn is_infinite(&self) -> bool {
        self.q_hat.is_infinite()
    }

    /// Sorted calibration nonconformity scores $S_{(1)} \le \dots \le S_{(n)}$.
    #[must_use]
    pub fn scores(&self) -> &[f64] {
        &self.scores
    }

    /// Evaluates simultaneous conformal error envelopes and classifies each
    /// candidate for Branch-and-Verify pruning relative to `top_k`.
    ///
    /// When `self.is_infinite()` is `true`, every candidate receives
    /// `half_width = +inf`, `lower_bound = -inf`, `upper_bound = +inf`, and
    /// [`PruneAction::EscalateVerify`] (zero unsafe pruning).
    ///
    /// # Errors
    ///
    /// Fails closed with [`BranchError::InvalidConfig`] when `approx_scores` is
    /// empty, `top_k == 0`, any score is non-finite, or any uncertainty is
    /// non-finite or negative; and [`BranchError::ShapeOrStrideMismatch`] when
    /// `uncertainties` length differs from `approx_scores`.
    pub fn verify_branch_set(
        &self,
        approx_scores: &[f32],
        uncertainties: Option<&[f32]>,
        top_k: usize,
    ) -> Result<BranchVerifySummary, BranchError> {
        validate_scores(approx_scores, "approx_scores")?;
        validate_uncertainties(uncertainties, approx_scores.len())?;
        if top_k == 0 {
            return Err(BranchError::InvalidConfig {
                detail: "top_k must be >= 1".to_string(),
            });
        }

        let n = approx_scores.len();
        let mut raw_bounds = Vec::with_capacity(n);
        let mut finite_lbs = Vec::with_capacity(n);

        for (i, &approx) in approx_scores.iter().enumerate() {
            let u_i = uncertainties.map_or(0.0_f64, |u| f64::from(u[i]));
            let (half_width, lower_bound, upper_bound) = if self.q_hat.is_infinite() {
                (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY)
            } else {
                let scale = u_i + self.eta;
                let hw = self.q_hat * scale;
                let approx_f64 = f64::from(approx);
                (hw, approx_f64 - hw, approx_f64 + hw)
            };
            if lower_bound.is_finite() {
                finite_lbs.push(lower_bound);
            }
            raw_bounds.push((approx, lower_bound, upper_bound, half_width));
        }

        let incumbent_lower_bound = if finite_lbs.is_empty() {
            f64::NEG_INFINITY
        } else {
            finite_lbs.sort_by(|a, b| b.total_cmp(a));
            let kth = top_k.min(finite_lbs.len());
            finite_lbs[kth - 1]
        };

        let mut envelopes = Vec::with_capacity(n);
        let mut pruned_count = 0usize;
        let mut kept_count = 0usize;
        let mut escalated_count = 0usize;

        for (i, (approx_score, lower_bound, upper_bound, half_width)) in
            raw_bounds.into_iter().enumerate()
        {
            let action = if !lower_bound.is_finite()
                || !upper_bound.is_finite()
                || !incumbent_lower_bound.is_finite()
            {
                PruneAction::EscalateVerify
            } else if upper_bound < incumbent_lower_bound {
                PruneAction::Prune
            } else if lower_bound >= incumbent_lower_bound {
                PruneAction::Keep
            } else {
                PruneAction::EscalateVerify
            };

            match action {
                PruneAction::Prune => pruned_count += 1,
                PruneAction::Keep => kept_count += 1,
                PruneAction::EscalateVerify => escalated_count += 1,
            }

            envelopes.push(CandidateEnvelope {
                candidate_index: i,
                approx_score,
                lower_bound,
                upper_bound,
                half_width,
                action,
            });
        }

        Ok(BranchVerifySummary {
            envelopes,
            incumbent_lower_bound,
            pruned_count,
            kept_count,
            escalated_count,
        })
    }

    /// Evaluates planning decision metrics and empirical conformal coverage
    /// against reference scores.
    ///
    /// # Errors
    ///
    /// Returns [`BranchError::InvalidConfig`] or [`BranchError::ShapeOrStrideMismatch`]
    /// on invalid inputs, mismatched slice lengths, or `top_k == 0`.
    pub fn evaluate_decision_metrics(
        &self,
        approx_scores: &[f32],
        ref_scores: &[f32],
        uncertainties: Option<&[f32]>,
        top_k: usize,
    ) -> Result<DecisionMetrics, BranchError> {
        validate_scores(approx_scores, "approx_scores")?;
        validate_pair_lengths(approx_scores.len(), ref_scores.len(), "ref_scores")?;
        validate_scores(ref_scores, "ref_scores")?;

        let summary = self.verify_branch_set(approx_scores, uncertainties, top_k)?;
        let effective_k = top_k.min(approx_scores.len());

        let (approx_top, _) = rank_top_k(
            approx_scores,
            None,
            effective_k,
            TieBreakPolicy::LowestIndex,
        )?;
        let (ref_top, _) = rank_top_k(ref_scores, None, effective_k, TieBreakPolicy::LowestIndex)?;

        let top1_flips = usize::from(approx_top[0].candidate_index != ref_top[0].candidate_index);

        let mut in_ref_top = vec![false; approx_scores.len()];
        for candidate in &ref_top {
            in_ref_top[candidate.candidate_index] = true;
        }
        let elite_overlap = approx_top
            .iter()
            .filter(|candidate| in_ref_top[candidate.candidate_index])
            .count();

        let empirical_set_covered =
            summary
                .envelopes
                .iter()
                .zip(ref_scores.iter())
                .all(|(env, &ref_score)| {
                    let r = f64::from(ref_score);
                    env.lower_bound <= r && r <= env.upper_bound
                });

        let pruned_false_negatives = summary
            .envelopes
            .iter()
            .filter(|env| env.action == PruneAction::Prune && in_ref_top[env.candidate_index])
            .count();

        Ok(DecisionMetrics {
            top1_flips,
            top_k: effective_k,
            elite_overlap,
            empirical_set_covered,
            pruned_false_negatives,
        })
    }
}

/// Evaluates pure numerical parity metrics between approximate and reference scores.
///
/// Strictly separated from [`DecisionMetrics`] so numerical differences are never
/// used as a proxy for decision stability (and vice versa).
///
/// # Errors
///
/// Returns [`BranchError::InvalidConfig`] when `approx_scores` is empty or any
/// score is non-finite, and [`BranchError::ShapeOrStrideMismatch`] when slice
/// lengths differ.
pub fn evaluate_numerical_metrics(
    approx_scores: &[f32],
    ref_scores: &[f32],
) -> Result<NumericalMetrics, BranchError> {
    validate_scores(approx_scores, "approx_scores")?;
    validate_pair_lengths(approx_scores.len(), ref_scores.len(), "ref_scores")?;
    validate_scores(ref_scores, "ref_scores")?;

    let mut max_abs_diff = 0.0_f64;
    let mut sum_abs_diff = 0.0_f64;
    let mut max_rel_diff = 0.0_f64;

    for (&approx, &ref_score) in approx_scores.iter().zip(ref_scores.iter()) {
        let approx_f64 = f64::from(approx);
        let ref_f64 = f64::from(ref_score);
        let abs_diff = (approx_f64 - ref_f64).abs();
        if abs_diff > max_abs_diff {
            max_abs_diff = abs_diff;
        }
        sum_abs_diff += abs_diff;

        let rel_diff = if abs_diff == 0.0 {
            0.0
        } else if ref_f64 == 0.0 {
            f64::INFINITY
        } else {
            abs_diff / ref_f64.abs()
        };
        if rel_diff > max_rel_diff {
            max_rel_diff = rel_diff;
        }
    }

    let mean_abs_diff = sum_abs_diff / (approx_scores.len() as f64);
    Ok(NumericalMetrics {
        max_abs_diff,
        mean_abs_diff,
        max_rel_diff,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use branchrt_core::ErrorCode;

    fn make_set<'a>(
        approx_scores: &'a [f32],
        ref_scores: &'a [f32],
        uncertainties: Option<&'a [f32]>,
    ) -> CalibrationSet<'a> {
        CalibrationSet {
            approx_scores,
            ref_scores,
            uncertainties,
        }
    }

    #[test]
    fn exact_finite_sample_quantile_and_infinite_fallback() {
        // n = 4, alpha = 0.1 => ceil(5 * 0.9) = ceil(4.5) = 5 > 4 => q_hat = inf
        let s1 = make_set(&[1.0, 2.0], &[1.1, 2.0], Some(&[0.0, 0.0]));
        let s2 = make_set(&[1.0, 2.0], &[1.2, 2.0], Some(&[0.0, 0.0]));
        let s3 = make_set(&[1.0, 2.0], &[1.3, 2.0], Some(&[0.0, 0.0]));
        let s4 = make_set(&[1.0, 2.0], &[1.4, 2.0], Some(&[0.0, 0.0]));
        let cal_inf = ConformalCalibrator::calibrate(&[s1, s2, s3, s4], 0.1, 1.0).unwrap();
        assert!(cal_inf.is_infinite());
        assert!(cal_inf.q_hat().is_infinite());
        assert_eq!(cal_inf.num_sets(), 4);
        assert!((cal_inf.alpha() - 0.1).abs() < 1e-12);
        assert!((cal_inf.eta() - 1.0).abs() < 1e-12);

        // Infinite quantile forces every candidate to EscalateVerify and 0 prunes.
        let summary = cal_inf
            .verify_branch_set(&[10.0, 0.0, -5.0], Some(&[0.1, 0.2, 0.3]), 1)
            .unwrap();
        assert_eq!(summary.pruned_count, 0);
        assert_eq!(summary.kept_count, 0);
        assert_eq!(summary.escalated_count, 3);
        assert!(summary.incumbent_lower_bound == f64::NEG_INFINITY);
        for env in &summary.envelopes {
            assert_eq!(env.action, PruneAction::EscalateVerify);
            assert!(env.half_width.is_infinite());
            assert_eq!(env.lower_bound, f64::NEG_INFINITY);
            assert_eq!(env.upper_bound, f64::INFINITY);
        }

        // n = 9, alpha = 0.2 => ceil(10 * 0.8) = 8 <= 9 => 8th smallest (index 7)
        let sets: Vec<CalibrationSet<'_>> = [
            ([1.0], [1.9]),
            ([1.0], [1.1]),
            ([1.0], [1.8]),
            ([1.0], [1.2]),
            ([1.0], [1.7]),
            ([1.0], [1.3]),
            ([1.0], [1.6]),
            ([1.0], [1.4]),
            ([1.0], [1.5]),
        ]
        .iter()
        .map(|(a, r)| make_set(a, r, None))
        .collect();
        // With eta = 1.0 and u = None (0.0), scores are |ref - approx| in f64.
        let cal = ConformalCalibrator::calibrate(&sets, 0.2, 1.0).unwrap();
        assert!(!cal.is_infinite());
        assert_eq!(cal.num_sets(), 9);
        let expected_8th = (1.8_f32 as f64 - 1.0_f64).abs() / 1.0_f64;
        assert!((cal.q_hat() - expected_8th).abs() < 1e-12);
    }

    #[test]
    fn valid_keep_prune_escalate_classification() {
        // Calibrate exact quantile q_hat = 0.5 using eta = 1.0, u = 0.0, n = 4, alpha = 0.25:
        // ceil(5 * 0.75) = 4 <= 4 => max score = 0.5.
        let a = [0.0_f32];
        let r1 = [0.1_f32];
        let r2 = [0.2_f32];
        let r3 = [0.3_f32];
        let r4 = [0.5_f32];
        let sets = [
            make_set(&a, &r1, None),
            make_set(&a, &r2, None),
            make_set(&a, &r3, None),
            make_set(&a, &r4, None),
        ];
        let cal = ConformalCalibrator::calibrate(&sets, 0.25, 1.0).unwrap();
        assert!((cal.q_hat() - 0.5).abs() < 1e-6);

        // Candidates with u = None => half_width = q_hat * 1.0 = 0.5:
        // idx 0: approx 10.0 => [9.5, 10.5]  (LB = 9.5)
        // idx 1: approx  8.0 => [7.5,  8.5]  (LB = 7.5) -> top_k=2 incumbent_lower_bound = 7.5
        // idx 2: approx  7.2 => [6.7,  7.7]  (straddles 7.5 => EscalateVerify)
        // idx 3: approx  6.0 => [5.5,  6.5]  (UB 6.5 < 7.5 => Prune)
        let summary = cal
            .verify_branch_set(&[10.0, 8.0, 7.2, 6.0], None, 2)
            .unwrap();
        assert!((summary.incumbent_lower_bound - 7.5).abs() < 1e-6);
        assert_eq!(summary.envelopes[0].action, PruneAction::Keep);
        assert_eq!(summary.envelopes[1].action, PruneAction::Keep);
        assert_eq!(summary.envelopes[2].action, PruneAction::EscalateVerify);
        assert_eq!(summary.envelopes[3].action, PruneAction::Prune);
        assert_eq!(summary.kept_count, 2);
        assert_eq!(summary.escalated_count, 1);
        assert_eq!(summary.pruned_count, 1);
    }

    #[test]
    fn soundness_invariant_covered_implies_zero_pruned_false_negatives() {
        // Construct deterministic exchangeable calibration & test sets with a LCG.
        let mut seed: u64 = 0x5EED_C0DE_1234_5678;
        let mut next_unit = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let bits = ((seed >> 40) as u32) as f32 / ((1u32 << 24) as f32);
            bits * 2.0 - 1.0 // in [-1, 1)
        };

        let num_cal = 29;
        let batch_len = 8;
        let mut cal_approx = Vec::with_capacity(num_cal);
        let mut cal_ref = Vec::with_capacity(num_cal);
        let mut cal_unc = Vec::with_capacity(num_cal);

        for _ in 0..num_cal {
            let mut a = Vec::with_capacity(batch_len);
            let mut r = Vec::with_capacity(batch_len);
            let mut u = Vec::with_capacity(batch_len);
            for idx in 0..batch_len {
                let base = (idx as f32) * 1.5;
                let unc = 0.05 + next_unit().abs() * 0.25;
                let noise = next_unit() * (unc + 0.01) * 0.8;
                a.push(base);
                r.push(base + noise);
                u.push(unc);
            }
            cal_approx.push(a);
            cal_ref.push(r);
            cal_unc.push(u);
        }

        let cal_sets: Vec<CalibrationSet<'_>> = (0..num_cal)
            .map(|j| make_set(&cal_approx[j], &cal_ref[j], Some(&cal_unc[j])))
            .collect();
        let cal = ConformalCalibrator::calibrate(&cal_sets, 0.1, 0.01).unwrap();
        assert!(!cal.is_infinite());

        let mut covered_count = 0usize;
        for _ in 0..40 {
            let mut a = Vec::with_capacity(batch_len);
            let mut r = Vec::with_capacity(batch_len);
            let mut u = Vec::with_capacity(batch_len);
            for idx in 0..batch_len {
                let base = (idx as f32) * 1.5;
                let unc = 0.05 + next_unit().abs() * 0.25;
                let noise = next_unit() * (unc + 0.01) * 0.8;
                a.push(base);
                r.push(base + noise);
                u.push(unc);
            }
            let dm = cal.evaluate_decision_metrics(&a, &r, Some(&u), 3).unwrap();
            if dm.empirical_set_covered {
                covered_count += 1;
                assert_eq!(dm.pruned_false_negatives, 0);
            }
        }
        assert!(covered_count > 0);
    }

    #[test]
    fn separation_of_numerical_and_decision_metrics() {
        let cal_approx = [0.0_f32, 1.0];
        let cal_ref = [0.0_f32, 1.0];
        let sets = [make_set(&cal_approx, &cal_ref, None); 19];
        let cal = ConformalCalibrator::calibrate(&sets, 0.1, 0.1).unwrap();

        // Case A: tiny numerical error flips top-1 (max_abs_diff = 2e-4, top1_flips = 1).
        let approx_flip = [1.0001_f32, 1.0000_f32, 0.1];
        let ref_flip = [1.0000_f32, 1.0001_f32, 0.1];
        let num_flip = evaluate_numerical_metrics(&approx_flip, &ref_flip).unwrap();
        let dec_flip = cal
            .evaluate_decision_metrics(&approx_flip, &ref_flip, None, 1)
            .unwrap();
        assert!(num_flip.max_abs_diff < 1e-3);
        assert_eq!(dec_flip.top1_flips, 1);
        assert_eq!(dec_flip.elite_overlap, 0);

        // Case B: large affine offset preserves ordering completely (large max_abs_diff, top1_flips = 0).
        let approx_affine = [100.0_f32, 50.0, 10.0];
        let ref_affine = [210.0_f32, 110.0, 30.0];
        let num_affine = evaluate_numerical_metrics(&approx_affine, &ref_affine).unwrap();
        let dec_affine = cal
            .evaluate_decision_metrics(&approx_affine, &ref_affine, None, 2)
            .unwrap();
        assert!(num_affine.max_abs_diff >= 100.0);
        assert_eq!(dec_affine.top1_flips, 0);
        assert_eq!(dec_affine.elite_overlap, 2);
    }

    #[test]
    fn fail_closed_validation_checks() {
        let valid_a = [1.0_f32, 2.0];
        let valid_r = [1.0_f32, 2.0];
        let valid_set = make_set(&valid_a, &valid_r, None);

        // Empty calibration sets
        let err = ConformalCalibrator::calibrate(&[], 0.1, 0.01).unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidConfig);

        // Invalid alpha
        for bad_alpha in [0.0, -0.1, 1.0, 1.1, f64::NAN, f64::INFINITY] {
            let err = ConformalCalibrator::calibrate(&[valid_set], bad_alpha, 0.01).unwrap_err();
            assert_eq!(err.code(), ErrorCode::InvalidConfig);
        }

        // Invalid eta
        for bad_eta in [0.0_f32, -1e-4, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let err = branch_set_nonconformity(valid_set, bad_eta).unwrap_err();
            assert_eq!(err.code(), ErrorCode::InvalidConfig);
            let err2 = ConformalCalibrator::calibrate(&[valid_set], 0.1, bad_eta).unwrap_err();
            assert_eq!(err2.code(), ErrorCode::InvalidConfig);
        }

        // Empty scores in calibration set
        let err = branch_set_nonconformity(make_set(&[], &[], None), 0.1).unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidConfig);

        // Non-finite scores
        let err = branch_set_nonconformity(make_set(&[f32::NAN], &[1.0], None), 0.1).unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidConfig);
        let err =
            branch_set_nonconformity(make_set(&[1.0], &[f32::INFINITY], None), 0.1).unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidConfig);

        // Negative or NaN uncertainty
        let err =
            branch_set_nonconformity(make_set(&[1.0], &[1.0], Some(&[-0.01])), 0.1).unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidConfig);
        let err =
            branch_set_nonconformity(make_set(&[1.0], &[1.0], Some(&[f32::NAN])), 0.1).unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidConfig);

        // Length mismatch
        let err = branch_set_nonconformity(make_set(&[1.0, 2.0], &[1.0], None), 0.1).unwrap_err();
        assert_eq!(err.code(), ErrorCode::ShapeOrStrideMismatch);
        let err = branch_set_nonconformity(make_set(&[1.0, 2.0], &[1.0, 2.0], Some(&[0.1])), 0.1)
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::ShapeOrStrideMismatch);

        // Verify-time fail-closed checks
        let cal = ConformalCalibrator::calibrate(&[valid_set], 0.5, 0.1).unwrap();
        assert_eq!(
            cal.verify_branch_set(&[], None, 1).unwrap_err().code(),
            ErrorCode::InvalidConfig
        );
        assert_eq!(
            cal.verify_branch_set(&[1.0, 2.0], None, 0)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidConfig
        );
        assert_eq!(
            cal.verify_branch_set(&[f32::INFINITY], None, 1)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidConfig
        );
        assert_eq!(
            cal.verify_branch_set(&[1.0, 2.0], Some(&[0.1]), 1)
                .unwrap_err()
                .code(),
            ErrorCode::ShapeOrStrideMismatch
        );
        assert_eq!(
            cal.verify_branch_set(&[1.0], Some(&[-0.1]), 1)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidConfig
        );

        // Numerical & decision metrics fail-closed checks
        assert_eq!(
            evaluate_numerical_metrics(&[1.0, 2.0], &[1.0])
                .unwrap_err()
                .code(),
            ErrorCode::ShapeOrStrideMismatch
        );
        assert_eq!(
            evaluate_numerical_metrics(&[], &[]).unwrap_err().code(),
            ErrorCode::InvalidConfig
        );
        assert_eq!(
            cal.evaluate_decision_metrics(&[1.0, 2.0], &[1.0], None, 1)
                .unwrap_err()
                .code(),
            ErrorCode::ShapeOrStrideMismatch
        );
        assert_eq!(
            cal.evaluate_decision_metrics(&[1.0], &[f32::NAN], None, 1)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidConfig
        );
    }

    #[test]
    fn zero_uncertainty_none_stabilized_by_eta() {
        let eta = 0.25_f32;
        let set = make_set(&[1.0, 2.0], &[1.5, 2.0], None);
        let score = branch_set_nonconformity(set, eta).unwrap();
        // S = |1.5 - 1.0| / (0.0 + 0.25) = 2.0
        assert!((score - 2.0).abs() < 1e-12);

        // n = 3, alpha = 0.25 => ceil(4 * 0.75) = 3 <= 3 => q_hat = 2.0
        let cal = ConformalCalibrator::calibrate(&[set, set, set], 0.25, eta).unwrap();
        assert!((cal.q_hat() - 2.0).abs() < 1e-12);

        // At verify time with None uncertainties: half_width = q_hat * eta = 2.0 * 0.25 = 0.5
        let summary = cal.verify_branch_set(&[3.0, 1.0], None, 1).unwrap();
        assert!((summary.envelopes[0].half_width - 0.5).abs() < 1e-12);
        assert!((summary.envelopes[0].lower_bound - 2.5).abs() < 1e-12);
        assert!((summary.envelopes[0].upper_bound - 3.5).abs() < 1e-12);
        assert_eq!(summary.envelopes[0].action, PruneAction::Keep);
        assert_eq!(summary.envelopes[1].action, PruneAction::Prune);
    }
}
