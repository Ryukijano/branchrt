#!/usr/bin/env python3
"""Conformal Branch-and-Verify simulation study for BranchRT Gate 2B.

Compares:
  1. Naive candidate-level marginal conformal calibration.
  2. Population-level max-score conformal calibration (finite-sample exact).
  3. Selective verification sets:
       - P_K            = {i : U_i >= tau_K}
       - S_verify^(K)   = {i : U_i >= tau_K and L_i <= upsilon_{K+1}}
       - S_verify^(1+K) = S_verify^(1) union S_verify^(K)
     where tau_K = KthLargest(L) and upsilon_{K+1} = (K+1)thLargest(U).

Stress tests:
  - Experiment 1: Grid over B in {64, 256, 1024, 4096}, K in {1, 10, 20, 30},
                  rho in {0.0, 0.3, 0.7, 0.9} (heteroskedastic correlated Gaussian).
  - Experiment 2: Heavy-tailed (Student-t nu=3, 5) and mis-scaled uncertainty u_i
                  (in-distribution heavy tail vs heteroskedastic mis-scaling).
  - Experiment 3: Adaptive multi-iteration CEM distribution shift
                  (cal on iter 0 vs test on iter 0, 5, 10 with variance collapse
                   and OOD error-scale shift + rolling recalibration control).
  - Experiment 4: Separate BF16-reference (J^ref) vs latent ground-truth (J*)
                  decision quality demonstrating the Optimizer's Curse.

Pure NumPy/SciPy on CPU, deterministic seed, outputs conformal_results.json.
"""

from __future__ import annotations

import json
import math
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy

ALPHA = 0.05
ETA = 1e-6
SEED = 20261228


def conformal_quantile(scores: np.ndarray, alpha: float = ALPHA) -> float:
    """Finite-sample split-conformal (1 - alpha) quantile.

    Returns the k-th smallest value of `scores` with k = ceil((n + 1) * (1 - alpha)),
    or +inf if k > n.
    """
    flat = np.asarray(scores, dtype=np.float64).ravel()
    n = flat.size
    if n == 0:
        raise ValueError("scores must be non-empty")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return float("inf")
    if k <= 0:
        return float(np.min(flat))
    # kth smallest is index k - 1 in 0-indexed sorted order.
    return float(np.partition(flat, k - 1)[k - 1])


def kth_largest(arr: np.ndarray, k: int, axis: int = -1) -> np.ndarray:
    """Returns k-th largest value (1-indexed) along `axis`; -inf if k > size."""
    size = arr.shape[axis]
    if k <= 0:
        raise ValueError("k must be >= 1")
    if k > size:
        out_shape = list(arr.shape)
        out_shape.pop(axis)
        return np.full(out_shape, -np.inf, dtype=arr.dtype)
    idx = size - k
    return np.partition(arr, idx, axis=axis).take(idx, axis=axis)


def topk_mask_deterministic(scores: np.ndarray, k: int) -> np.ndarray:
    """Exact top-k boolean mask along last axis with lowest-index tie-break.

    Matches BranchRT's deterministic ranking convention (higher score wins; ties
    go to smaller candidate index).
    """
    # Use mergesort on (-scores) for stable tie-breaking preserving lower index first.
    order = np.argsort(-scores, axis=-1, kind="mergesort")
    mask = np.zeros(scores.shape, dtype=bool)
    topk_idx = order[..., :k]
    np.put_along_axis(mask, topk_idx, True, axis=-1)
    return mask


def selective_verify_sets(
    lower: np.ndarray,
    upper: np.ndarray,
    k: int,
) -> dict[str, np.ndarray]:
    """Compute C_in^(K), C_out^(K), P_K, and S_verify^(K) row-wise.

    Definitions:
      tau_K         = KthLargest(L)
      upsilon_{K+1} = (K+1)thLargest(U)   (-inf if K == B)
      C_in^(K)      = {i : L_i > upsilon_{K+1}}
      C_out^(K)     = {i : U_i < tau_K}
      P_K           = {i : U_i >= tau_K}
      S_verify^(K)  = {i : U_i >= tau_K and L_i <= upsilon_{K+1}}
    """
    if lower.shape != upper.shape:
        raise ValueError("lower and upper must have identical shapes")
    tau_k = kth_largest(lower, k, axis=-1)[..., None]
    ups_kp1 = kth_largest(upper, k + 1, axis=-1)[..., None]
    c_in = lower > ups_kp1
    c_out = upper < tau_k
    p_k = upper >= tau_k
    s_verify = (upper >= tau_k) & (lower <= ups_kp1)
    return {
        "tau_k": tau_k,
        "upsilon_kp1": ups_kp1,
        "c_in": c_in,
        "c_out": c_out,
        "p_k": p_k,
        "s_verify": s_verify,
    }


def recover_topk_after_verify(
    lower: np.ndarray,
    upper: np.ndarray,
    j_hat: np.ndarray,
    j_ref: np.ndarray,
    k: int,
    verify_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Recover top-K mask and top-1 index after verifying `verify_mask` with J^ref.

    Certified-in items (L_i > upsilon_{K+1}) are kept directly without verifying.
    Remaining slots K - |C_in| are filled from verified items (or fallback to
    unverified j_hat inside P_K if joint coverage failed and fewer than K - |C_in|
    candidates are in verify_mask). For top-1 selection among verified/estimate
    scores, uses J^ref on verified candidates and j_hat otherwise (matching a real
    runtime that only replaces scores of verified candidates).
    """
    n_prob, _ = j_hat.shape
    hybrid_scores = np.where(verify_mask, j_ref, j_hat)
    sets = selective_verify_sets(lower, upper, k)
    c_in = sets["c_in"]
    p_k = sets["p_k"]
    # For top-K set recovery, respect certified-in items if |C_in| <= K; otherwise
    # (only possible if coverage failed) fall back to ranking hybrid scores.
    pred_topk = np.zeros_like(c_in, dtype=bool)
    pred_top1 = np.empty(n_prob, dtype=np.int64)
    for row in range(n_prob):
        in_idx = np.flatnonzero(c_in[row])
        if in_idx.size <= k and np.all(verify_mask[row] | c_in[row] | ~p_k[row]):
            pred_topk[row, in_idx] = True
            need = k - in_idx.size
            if need > 0:
                pool = np.flatnonzero(p_k[row] & ~c_in[row])
                if pool.size >= need:
                    # Stable sort descending by hybrid score, tie-break lowest index.
                    order = np.argsort(-hybrid_scores[row, pool], kind="mergesort")
                    pred_topk[row, pool[order[:need]]] = True
                else:
                    # Only reachable on miscoverage or malformed bounds.
                    order = np.argsort(-hybrid_scores[row], kind="mergesort")
                    pred_topk[row] = False
                    pred_topk[row, order[:k]] = True
        else:
            order = np.argsort(-hybrid_scores[row], kind="mergesort")
            pred_topk[row, order[:k]] = True
        # Top-1 chosen by argmax over hybrid_scores inside pred_topk (lowest index ties).
        cand = np.flatnonzero(pred_topk[row])
        best_local = int(np.argmax(hybrid_scores[row, cand]))
        pred_top1[row] = int(cand[best_local])
    return pred_topk, pred_top1


def generate_population(
    rng: np.random.Generator,
    n_probs: int,
    b: int,
    rho: float,
    *,
    j_std: float = 1.0,
    noise_scale: float = 0.08,
    u_sigma: float = 0.45,
    heavy_df: float | None = None,
    miscal_exponent: float = 0.0,
    bias_shift: float = 0.0,
    scale_shift: float = 1.0,
    model_err_std: float = 0.0,
    model_err_rho: float = 0.0,
) -> dict[str, np.ndarray]:
    """Generate synthetic CEM planning problems with correlated heteroskedastic residuals.

    Model (exact causal DAG: J* -> J^ref -> J_hat):
      J_star[j,i] ~ N(0, j_std^2)
      J_ref[j, i] = J_star[j, i] + model_err[j, i]   (so J* = J^ref - model_err; Smith & Winkler Optimizer's Curse)
      u[j, i]     = noise_scale * exp(N(0, u_sigma^2))
      eps_norm    = sqrt(rho)*g[j] + sqrt(1-rho)*z[j, i]  (Gaussian or scaled Student-t)
      err[j, i]   = scale_shift * (u[j, i] ** (1 + miscal_exponent) / noise_scale**miscal_exponent)
                    * eps_norm + bias_shift
      J_hat[j, i] = J_ref[j, i] - err[j, i]
    """
    j_star = rng.normal(0.0, j_std, size=(n_probs, b))
    if model_err_std > 0.0:
        mg = rng.normal(0.0, 1.0, size=(n_probs, 1))
        mz = rng.normal(0.0, 1.0, size=(n_probs, b))
        m_eps = math.sqrt(model_err_rho) * mg + math.sqrt(1.0 - model_err_rho) * mz
        j_ref = j_star + model_err_std * m_eps
    else:
        j_ref = j_star

    # Heteroskedastic uncertainty proxy (realistic across diverse action sequences).
    log_u = rng.normal(0.0, u_sigma, size=(n_probs, b))
    u = noise_scale * np.exp(log_u)

    if heavy_df is None:
        g = rng.normal(0.0, 1.0, size=(n_probs, 1))
        z = rng.normal(0.0, 1.0, size=(n_probs, b))
        eps_norm = math.sqrt(rho) * g + math.sqrt(1.0 - rho) * z
    else:
        # Unit-variance-normalized Student-t for df > 2 so comparisons isolate tail heaviness.
        norm_factor = math.sqrt((heavy_df - 2.0) / heavy_df) if heavy_df > 2 else 1.0
        g = rng.standard_t(heavy_df, size=(n_probs, 1)) * norm_factor
        z = rng.standard_t(heavy_df, size=(n_probs, b)) * norm_factor
        eps_norm = math.sqrt(rho) * g + math.sqrt(1.0 - rho) * z

    if miscal_exponent != 0.0:
        true_scale = scale_shift * noise_scale * (np.exp(log_u) ** (1.0 + miscal_exponent))
    else:
        true_scale = scale_shift * u

    err = true_scale * eps_norm + bias_shift
    j_hat = j_ref - err

    return {
        "j_ref": j_ref,
        "j_hat": j_hat,
        "u": u,
        "j_star": j_star,
        "err": err,
    }


def evaluate_method(
    j_ref: np.ndarray,
    j_hat: np.ndarray,
    u: np.ndarray,
    q_hat: float,
    k: int,
    *,
    j_star: np.ndarray | None = None,
    eta: float = ETA,
) -> dict[str, float]:
    """Evaluate interval coverage, verification fraction, and decision metrics."""
    n_probs, b = j_ref.shape
    half_width = q_hat * (u + eta)
    lower = j_hat - half_width
    upper = j_hat + half_width

    covered_elem = (j_ref >= lower) & (j_ref <= upper)
    cand_cov = float(np.mean(covered_elem))
    joint_cov_mask = np.all(covered_elem, axis=1)
    joint_cov = float(np.mean(joint_cov_mask))
    exp_uncovered = float(np.mean(np.sum(~covered_elem, axis=1)))
    avg_half_width = float(np.mean(half_width))

    true_topk = topk_mask_deterministic(j_ref, k)
    true_top1_idx = np.argmax(j_ref, axis=1)
    true_top1_val = j_ref[np.arange(n_probs), true_top1_idx]
    unverified_top1_idx = np.argmax(j_hat, axis=1)
    unverified_top1_regret = float(
        np.mean(true_top1_val - j_ref[np.arange(n_probs), unverified_top1_idx])
    )
    unverified_topk = topk_mask_deterministic(j_hat, k)
    unverified_topk_exact = float(np.mean(np.all(unverified_topk == true_topk, axis=1)))

    # Sets for K
    sets_k = selective_verify_sets(lower, upper, k)
    p_k = sets_k["p_k"]
    s_k = sets_k["s_verify"]
    c_in_k = sets_k["c_in"]

    # Also compute S_verify^(1) union S_verify^(K) for exact top-1 ordering + top-K set
    if k == 1:
        s_1k = s_k
    else:
        sets_1 = selective_verify_sets(lower, upper, 1)
        s_1k = s_k | sets_1["s_verify"]

    # Missed-swap diagnostics: any true top-K candidate excluded from P_K, or
    # any certified-in candidate not in true top-K.
    missed_in_pk = np.any(true_topk & ~p_k, axis=1)
    false_c_in = np.any(c_in_k & ~true_topk, axis=1)
    missed_swap_sk = missed_in_pk | false_c_in

    # Top-K & top-1 recovery under P_K, S_verify^(K), and S_verify^(1+K)
    pred_topk_pk, pred_top1_pk = recover_topk_after_verify(lower, upper, j_hat, j_ref, k, p_k)
    pred_topk_sk, pred_top1_sk = recover_topk_after_verify(lower, upper, j_hat, j_ref, k, s_k)
    pred_topk_1k, pred_top1_1k = recover_topk_after_verify(lower, upper, j_hat, j_ref, k, s_1k)

    # Check ordering mistake inside C_in^(K) when using S_verify^(K) alone (for K > 1)
    sk_top1_miss_cond = 0.0
    if np.any(joint_cov_mask):
        sk_top1_miss_cond = float(
            np.mean(pred_top1_sk[joint_cov_mask] != true_top1_idx[joint_cov_mask])
        )

    out: dict[str, float] = {
        "q_hat": float(q_hat),
        "avg_half_width": avg_half_width,
        "cand_coverage": cand_cov,
        "joint_coverage": joint_cov,
        "expected_uncovered": exp_uncovered,
        "pk_verify_frac": float(np.mean(p_k)),
        "sk_verify_frac": float(np.mean(s_k)),
        "s1k_verify_frac": float(np.mean(s_1k)),
        "c_in_frac": float(np.mean(c_in_k)),
        "pk_missed_swap_rate": float(np.mean(missed_in_pk)),
        "sk_missed_swap_rate": float(np.mean(missed_swap_sk)),
        "pk_missed_swap_cond_cov": (
            float(np.mean(missed_in_pk[joint_cov_mask])) if np.any(joint_cov_mask) else 0.0
        ),
        "sk_missed_swap_cond_cov": (
            float(np.mean(missed_swap_sk[joint_cov_mask])) if np.any(joint_cov_mask) else 0.0
        ),
        "sk_top1_mismatch_cond_cov": sk_top1_miss_cond,
        "s1k_top1_mismatch_cond_cov": (
            float(np.mean(pred_top1_1k[joint_cov_mask] != true_top1_idx[joint_cov_mask]))
            if np.any(joint_cov_mask)
            else 0.0
        ),
        "unverified_topk_exact": unverified_topk_exact,
        "unverified_top1_regret_ref": unverified_top1_regret,
        "pk_topk_exact": float(np.mean(np.all(pred_topk_pk == true_topk, axis=1))),
        "sk_topk_exact": float(np.mean(np.all(pred_topk_sk == true_topk, axis=1))),
        "s1k_topk_exact": float(np.mean(np.all(pred_topk_1k == true_topk, axis=1))),
        "pk_top1_regret_ref": float(
            np.mean(true_top1_val - j_ref[np.arange(n_probs), pred_top1_pk])
        ),
        "sk_top1_regret_ref": float(
            np.mean(true_top1_val - j_ref[np.arange(n_probs), pred_top1_sk])
        ),
        "s1k_top1_regret_ref": float(
            np.mean(true_top1_val - j_ref[np.arange(n_probs), pred_top1_1k])
        ),
        "sk_topk_decision_err": float(np.mean(np.any(pred_topk_sk != true_topk, axis=1))),
        "pk_topk_decision_err": float(np.mean(np.any(pred_topk_pk != true_topk, axis=1))),
        "frac_zero_verify_sk": float(np.mean(np.sum(s_k, axis=1) == 0)),
    }

    if j_star is not None:
        star_max = np.max(j_star, axis=1)
        idx_ar = np.arange(n_probs)
        out.update(
            {
                "oracle_ref_top1_regret_star": float(
                    np.mean(star_max - j_star[idx_ar, true_top1_idx])
                ),
                "oracle_ref_optimism_bias": float(
                    np.mean(j_ref[idx_ar, true_top1_idx] - j_star[idx_ar, true_top1_idx])
                ),
                "unverified_top1_regret_star": float(
                    np.mean(star_max - j_star[idx_ar, unverified_top1_idx])
                ),
                "sk_top1_regret_star": float(
                    np.mean(star_max - j_star[idx_ar, pred_top1_sk])
                ),
                "pk_top1_regret_star": float(
                    np.mean(star_max - j_star[idx_ar, pred_top1_pk])
                ),
                "s1k_top1_regret_star": float(
                    np.mean(star_max - j_star[idx_ar, pred_top1_1k])
                ),
            }
        )
    return out


def calibrate_both(
    cal_data: dict[str, np.ndarray],
    alpha: float = ALPHA,
    eta: float = ETA,
) -> tuple[float, float]:
    """Return (q_marginal, q_max) from calibration populations."""
    norm_res = np.abs(cal_data["j_ref"] - cal_data["j_hat"]) / (cal_data["u"] + eta)
    q_marg = conformal_quantile(norm_res.ravel(), alpha=alpha)
    pop_max = np.max(norm_res, axis=1)
    q_max = conformal_quantile(pop_max, alpha=alpha)
    return q_marg, q_max


def run_exp1_grid(rng: np.random.Generator) -> list[dict[str, Any]]:
    """Grid over B, K, rho comparing naive marginal vs population max-score."""
    bs = [64, 256, 1024, 4096]
    ks = [1, 10, 20, 30]
    rhos = [0.0, 0.3, 0.7, 0.9]
    n_cal = 400
    n_test = 600
    rows: list[dict[str, Any]] = []
    for b in bs:
        for rho in rhos:
            cal = generate_population(rng, n_cal, b, rho)
            test = generate_population(rng, n_test, b, rho)
            q_marg, q_max = calibrate_both(cal, alpha=ALPHA)
            # Theoretical independence joint coverage for marginal calibration.
            indep_joint_theory = (1.0 - ALPHA) ** b
            for k in ks:
                m_res = evaluate_method(
                    test["j_ref"], test["j_hat"], test["u"], q_marg, k
                )
                x_res = evaluate_method(
                    test["j_ref"], test["j_hat"], test["u"], q_max, k
                )
                rows.append(
                    {
                        "B": b,
                        "K": k,
                        "rho": rho,
                        "n_cal": n_cal,
                        "n_test": n_test,
                        "indep_joint_theory_marg": indep_joint_theory,
                        "marginal": m_res,
                        "max_score": x_res,
                    }
                )
    return rows


def run_exp2_stress_tails(rng: np.random.Generator) -> list[dict[str, Any]]:
    """Heavy-tailed (Student-t) and heteroskedastic mis-scaled u_i stress tests."""
    b = 256
    k = 10
    rho = 0.7
    n_cal = 500
    n_test = 1000
    regimes = [
        {"name": "gaussian_well_scaled", "heavy_df": None, "miscal_exp": 0.0, "test_miscal_exp": 0.0, "test_scale": 1.0},
        {"name": "student_t_df5_exch", "heavy_df": 5.0, "miscal_exp": 0.0, "test_miscal_exp": 0.0, "test_scale": 1.0},
        {"name": "student_t_df3_exch", "heavy_df": 3.0, "miscal_exp": 0.0, "test_miscal_exp": 0.0, "test_scale": 1.0},
        {"name": "heterosked_miscal_exch", "heavy_df": None, "miscal_exp": 0.8, "test_miscal_exp": 0.8, "test_scale": 1.0},
        {"name": "heterosked_miscal_shift", "heavy_df": None, "miscal_exp": 0.0, "test_miscal_exp": 0.8, "test_scale": 1.0},
        {"name": "student_t_df3_plus_miscal_exch", "heavy_df": 3.0, "miscal_exp": 0.8, "test_miscal_exp": 0.8, "test_scale": 1.0},
        {"name": "unmodeled_2x_scale_shift", "heavy_df": None, "miscal_exp": 0.0, "test_miscal_exp": 0.0, "test_scale": 2.0},
    ]
    rows: list[dict[str, Any]] = []
    for cfg in regimes:
        cal = generate_population(
            rng, n_cal, b, rho, heavy_df=cfg["heavy_df"], miscal_exponent=cfg["miscal_exp"]
        )
        test = generate_population(
            rng,
            n_test,
            b,
            rho,
            heavy_df=cfg["heavy_df"],
            miscal_exponent=cfg["test_miscal_exp"],
            scale_shift=cfg["test_scale"],
        )
        q_marg, q_max = calibrate_both(cal, alpha=ALPHA)
        rows.append(
            {
                "regime": cfg["name"],
                "B": b,
                "K": k,
                "rho": rho,
                "marginal": evaluate_method(test["j_ref"], test["j_hat"], test["u"], q_marg, k),
                "max_score": evaluate_method(test["j_ref"], test["j_hat"], test["u"], q_max, k),
            }
        )
    return rows


def run_exp3_cem_shift(rng: np.random.Generator) -> list[dict[str, Any]]:
    """Adaptive multi-iteration CEM distribution shift (cal on iter 0 vs iter 0/5/10).

    Models CEM variance collapse:
      - At iter t, elite action std contracts by gamma^t (gamma = 0.72), so J_ref
        spread narrows sharply: j_std(t) = 1.0 * 0.72^t.
      - Simultaneously, approximation error increases in relative curvature / OOD
        corners (we test BOTH constant absolute noise AND mild OOD drift where
        error scale grows by (1 + 0.12*t) and bias shifts by 0.03*t, which breaks
        exchangeability as CEM concentrates onto high-value adversarial pockets).
      - Also reports per-iteration recalibration (cal_iter == test_iter) as control.
    """
    b = 256
    k = 10
    rho = 0.7
    n_cal = 400
    n_test = 1000
    gamma = 0.72

    def make_iter(t: int, n: int, drift: bool) -> dict[str, np.ndarray]:
        j_std_t = 1.0 * (gamma**t)
        scale_t = (1.0 + 0.12 * t) if drift else 1.0
        bias_t = (0.03 * t) if drift else 0.0
        # Uncertainty proxy u partially shrinks as action variance shrinks (under-estimates OOD error!).
        u_scale_t = 0.08 * (0.90**t)
        data = generate_population(
            rng,
            n,
            b,
            rho,
            j_std=j_std_t,
            noise_scale=0.08,
            scale_shift=scale_t,
            bias_shift=bias_t,
        )
        # Apply realistic shrinking u_i proxy while true error grew/remained larger.
        data["u"] = data["u"] * (u_scale_t / 0.08)
        return data

    rows: list[dict[str, Any]] = []
    for scenario, drift in [("variance_collapse_only", False), ("collapse_plus_ood_drift", True)]:
        cal0 = make_iter(0, n_cal, drift)
        q_marg_0, q_max_0 = calibrate_both(cal0, alpha=ALPHA)
        for t in [0, 2, 5, 10]:
            test_t = make_iter(t, n_test, drift)
            cal_t = make_iter(t, n_cal, drift)
            _, q_max_t = calibrate_both(cal_t, alpha=ALPHA)
            rows.append(
                {
                    "scenario": scenario,
                    "iter": t,
                    "j_std": 1.0 * (gamma**t),
                    "static_cal0_marginal": evaluate_method(
                        test_t["j_ref"], test_t["j_hat"], test_t["u"], q_marg_0, k
                    ),
                    "static_cal0_max_score": evaluate_method(
                        test_t["j_ref"], test_t["j_hat"], test_t["u"], q_max_0, k
                    ),
                    "recal_iter_t_max_score": evaluate_method(
                        test_t["j_ref"], test_t["j_hat"], test_t["u"], q_max_t, k
                    ),
                }
            )
    return rows


def run_exp4_optimizers_curse(rng: np.random.Generator) -> list[dict[str, Any]]:
    """Separate BF16-reference (J^ref) vs latent ground-truth (J*) regret."""
    b = 256
    k = 10
    rho = 0.7
    n_cal = 400
    n_test = 1000
    rows: list[dict[str, Any]] = []
    for noise_scale in [0.05, 0.15, 0.30]:
        for model_err_std in [0.0, 0.10, 0.30, 0.50]:
            cal = generate_population(rng, n_cal, b, rho, noise_scale=noise_scale)
            test = generate_population(
                rng,
                n_test,
                b,
                rho,
                noise_scale=noise_scale,
                model_err_std=model_err_std,
                model_err_rho=0.2,
            )
            _, q_max = calibrate_both(cal, alpha=ALPHA)
            q_marg, _ = calibrate_both(cal, alpha=ALPHA)
            ev_max = evaluate_method(
                test["j_ref"], test["j_hat"], test["u"], q_max, k, j_star=test["j_star"]
            )
            ev_marg = evaluate_method(
                test["j_ref"], test["j_hat"], test["u"], q_marg, k, j_star=test["j_star"]
            )
            rows.append(
                {
                    "B": b,
                    "K": k,
                    "rho": rho,
                    "noise_scale": noise_scale,
                    "model_err_std": model_err_std,
                    "max_score": ev_max,
                    "marginal": ev_marg,
                }
            )
    return rows


def run_exp5_exact_theorem_checks(rng: np.random.Generator) -> dict[str, Any]:
    """Numerical check of S_verify^(K) ordering caveat and tie counterexample."""
    # Check 1: On 2,000 random populations where coverage holds by construction,
    # compare exact top-K recovery and top-1 mismatch for S_verify^(K) vs S_verify^(1+K).
    n_probs, b, k = 2000, 128, 10
    data = generate_population(rng, n_probs, b, rho=0.5, noise_scale=0.15)
    # Oracle exact per-problem max score => 100% joint coverage by construction.
    norm_res = np.abs(data["j_ref"] - data["j_hat"]) / (data["u"] + ETA)
    oracle_q = np.max(norm_res, axis=1, keepdims=True)
    hw = oracle_q * (data["u"] + ETA)
    lower = data["j_hat"] - hw
    upper = data["j_hat"] + hw
    true_topk = topk_mask_deterministic(data["j_ref"], k)
    true_top1 = np.argmax(data["j_ref"], axis=1)

    sets_k = selective_verify_sets(lower, upper, k)
    sets_1 = selective_verify_sets(lower, upper, 1)
    sk = sets_k["s_verify"]
    s1k = sk | sets_1["s_verify"]
    pk = sets_k["p_k"]

    _, top1_pk = recover_topk_after_verify(lower, upper, data["j_hat"], data["j_ref"], k, pk)
    ptk_sk, top1_sk = recover_topk_after_verify(lower, upper, data["j_hat"], data["j_ref"], k, sk)
    ptk_1k, top1_1k = recover_topk_after_verify(lower, upper, data["j_hat"], data["j_ref"], k, s1k)

    # Check 2: Tie counterexample showing strict `U_i > tau_K` fails while `>=` succeeds.
    l_tie = np.array([[1.0, 1.0, 0.0]])
    u_tie = np.array([[1.0, 1.0, 0.5]])
    j_ref_tie = np.array([[1.0, 1.0, 0.0]])
    tau_1 = float(kth_largest(l_tie[0], 1))
    strict_pk = u_tie[0] > tau_1
    nonstrict_pk = u_tie[0] >= tau_1

    return {
        "n_probs": n_probs,
        "B": b,
        "K": k,
        "pk_missed_topk": int(np.sum(np.any(true_topk & ~pk, axis=1))),
        "sk_missed_topk": int(np.sum(np.any(ptk_sk != true_topk, axis=1))),
        "s1k_missed_topk": int(np.sum(np.any(ptk_1k != true_topk, axis=1))),
        "pk_top1_mismatch": int(np.sum(top1_pk != true_top1)),
        "sk_top1_mismatch": int(np.sum(top1_sk != true_top1)),
        "s1k_top1_mismatch": int(np.sum(top1_1k != true_top1)),
        "pk_mean_verify_frac": float(np.mean(pk)),
        "sk_mean_verify_frac": float(np.mean(sk)),
        "s1k_mean_verify_frac": float(np.mean(s1k)),
        "tie_counterexample_strict_pk_empty": bool(not np.any(strict_pk)),
        "tie_counterexample_nonstrict_pk_size": int(np.sum(nonstrict_pk)),
        "tie_counterexample_true_top1_in_strict": bool(strict_pk[int(np.argmax(j_ref_tie[0]))]),
    }


def main() -> int:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)

    results: dict[str, Any] = {
        "metadata": {
            "seed": SEED,
            "alpha": ALPHA,
            "eta": ETA,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "device": "CPU",
        },
        "exp1_grid": run_exp1_grid(rng),
        "exp2_stress_tails": run_exp2_stress_tails(rng),
        "exp3_cem_shift": run_exp3_cem_shift(rng),
        "exp4_optimizers_curse": run_exp4_optimizers_curse(rng),
        "exp5_theorem_checks": run_exp5_exact_theorem_checks(rng),
    }
    results["metadata"]["runtime_s"] = round(time.perf_counter() - t0, 3)

    out_path = Path(__file__).resolve().parent / "conformal_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} in {results['metadata']['runtime_s']:.2f}s")

    # Compact console summary for key checks
    ex5 = results["exp5_theorem_checks"]
    print(
        f"Exp5 theorem checks (n={ex5['n_probs']}): "
        f"sk_missed_topk={ex5['sk_missed_topk']}, "
        f"sk_top1_mismatch={ex5['sk_top1_mismatch']}, "
        f"s1k_top1_mismatch={ex5['s1k_top1_mismatch']}, "
        f"pk_top1_mismatch={ex5['pk_top1_mismatch']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
