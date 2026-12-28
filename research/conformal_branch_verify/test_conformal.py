#!/usr/bin/env python3
"""Unit and property tests for conformal branch-and-verify mathematics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sim_conformal import (
    ALPHA,
    ETA,
    calibrate_both,
    conformal_quantile,
    evaluate_method,
    generate_population,
    kth_largest,
    recover_topk_after_verify,
    selective_verify_sets,
    topk_mask_deterministic,
)


def test_conformal_quantile_finite_sample_correction() -> None:
    scores = np.arange(1.0, 21.0)  # n = 20
    # ceil((20 + 1) * 0.95) = ceil(19.95) = 20 -> max element (20.0)
    assert conformal_quantile(scores, alpha=0.05) == 20.0
    # For n = 19, ceil(20 * 0.95) = 19 -> 19.0
    assert conformal_quantile(np.arange(1.0, 20.0), alpha=0.05) == 19.0
    # For n = 10, ceil(11 * 0.95) = ceil(10.45) = 11 > 10 -> +inf
    assert math.isinf(conformal_quantile(np.arange(1.0, 11.0), alpha=0.05))
    # Invalid inputs fail closed
    with pytest.raises(ValueError):
        conformal_quantile(np.array([]), alpha=0.05)
    with pytest.raises(ValueError):
        conformal_quantile(scores, alpha=0.0)
    with pytest.raises(ValueError):
        conformal_quantile(scores, alpha=1.0)


def test_kth_largest_and_edge_k_eq_b() -> None:
    arr = np.array([[3.0, 1.0, 4.0, 2.0]])
    assert kth_largest(arr, 1)[0] == 4.0
    assert kth_largest(arr, 4)[0] == 1.0
    assert kth_largest(arr, 5)[0] == -np.inf


def test_exact_partition_and_disjointness() -> None:
    rng = np.random.default_rng(7)
    for b in [5, 32, 128]:
        center = rng.normal(size=(200, b))
        half = rng.uniform(0.0, 2.0, size=(200, b))
        lower, upper = center - half, center + half
        for k in [1, 2, min(5, b), b]:
            sets = selective_verify_sets(lower, upper, k)
            c_in, c_out, p_k, s_v = (
                sets["c_in"],
                sets["c_out"],
                sets["p_k"],
                sets["s_verify"],
            )
            # C_in, S_verify, C_out form an exact partition of {0, ..., B-1}
            assert not np.any(c_in & c_out)
            assert not np.any(c_in & s_v)
            assert not np.any(c_out & s_v)
            assert np.all(c_in | s_v | c_out)
            # P_K == C_in union S_verify == complement(C_out)
            assert np.array_equal(p_k, c_in | s_v)
            assert np.array_equal(p_k, ~c_out)
            # |C_in| <= K always
            assert np.all(np.sum(c_in, axis=1) <= k)


def test_zero_missed_swaps_under_joint_coverage_including_ties() -> None:
    rng = np.random.default_rng(123)
    # Mix continuous and heavily tied populations
    for ties in [False, True]:
        n_probs, b, k = 500, 32, 5
        if ties:
            j_ref = rng.integers(-2, 3, size=(n_probs, b)).astype(np.float64)
            err = rng.integers(-1, 2, size=(n_probs, b)).astype(np.float64) * 0.5
        else:
            j_ref = rng.normal(size=(n_probs, b))
            err = rng.normal(0.0, 0.3, size=(n_probs, b))
        j_hat = j_ref - err
        # Guaranteed joint coverage via exact max radius + slack
        half = np.max(np.abs(err), axis=1, keepdims=True) + rng.uniform(0.0, 0.2, (n_probs, 1))
        lower, upper = j_hat - half, j_hat + half
        true_topk = topk_mask_deterministic(j_ref, k)
        sets = selective_verify_sets(lower, upper, k)

        # No true top-K element can ever fall into C_out (i.e., outside P_K)
        assert not np.any(true_topk & ~sets["p_k"])
        # Every certified-in element must truly belong to top-K
        assert not np.any(sets["c_in"] & ~true_topk)
        # Exact top-K SET recovery using S_verify^(K)
        pred_sk, _ = recover_topk_after_verify(lower, upper, j_hat, j_ref, k, sets["s_verify"])
        assert np.array_equal(pred_sk, true_topk)
        # Exact top-K SET recovery using P_K
        pred_pk, _ = recover_topk_after_verify(lower, upper, j_hat, j_ref, k, sets["p_k"])
        assert np.array_equal(pred_pk, true_topk)


def test_counterexample_strict_inequality_fails_on_ties() -> None:
    lower = np.array([[1.0, 1.0, 0.0]])
    upper = np.array([[1.0, 1.0, 0.5]])
    tau_1 = float(kth_largest(lower[0], 1))
    # Strict `U_i > tau_1` produces an EMPTY verification set, missing both tied winners!
    assert np.sum(upper[0] > tau_1) == 0
    # Non-strict `U_i >= tau_1` safely includes both tied winners.
    assert np.sum(upper[0] >= tau_1) == 2


def test_counterexample_sk_does_not_guarantee_top1_ordering_for_k_gt_1() -> None:
    # B=4, K=2: items 0 and 1 are both certified IN (L > upsilon_3 = 0.0),
    # yet their estimates invert their true top-1 ordering!
    j_ref = np.array([[10.0, 9.0, 0.0, -1.0]])
    j_hat = np.array([[9.2, 9.8, -0.5, -1.0]])
    lower = np.array([[8.5, 9.0, -1.0, -2.0]])
    upper = np.array([[10.5, 10.6, 0.0, 0.0]])
    assert np.all((j_ref >= lower) & (j_ref <= upper))

    sets_k = selective_verify_sets(lower, upper, k=2)
    # S_verify^(2) is completely EMPTY — zero candidates verified!
    assert not np.any(sets_k["s_verify"])
    pred_topk, pred_top1_sk = recover_topk_after_verify(
        lower, upper, j_hat, j_ref, k=2, verify_mask=sets_k["s_verify"]
    )
    # Top-2 SET is exact ({0, 1}), yet top-1 winner is WRONG (picks 1 instead of 0)!
    assert np.array_equal(pred_topk, np.array([[True, True, False, False]]))
    assert pred_top1_sk[0] == 1
    assert np.argmax(j_ref[0]) == 0

    # Adding S_verify^(1) fixes top-1 unconditionally.
    sets_1 = selective_verify_sets(lower, upper, k=1)
    s_1k = sets_k["s_verify"] | sets_1["s_verify"]
    assert s_1k[0, 0] and s_1k[0, 1]
    _, pred_top1_1k = recover_topk_after_verify(lower, upper, j_hat, j_ref, k=2, verify_mask=s_1k)
    assert pred_top1_1k[0] == 0


def test_marginal_fails_joint_coverage_while_max_score_holds() -> None:
    rng = np.random.default_rng(2026)
    cal = generate_population(rng, 400, 256, rho=0.0)
    test = generate_population(rng, 400, 256, rho=0.0)
    q_marg, q_max = calibrate_both(cal, alpha=ALPHA)
    ev_m = evaluate_method(test["j_ref"], test["j_hat"], test["u"], q_marg, k=10, eta=ETA)
    ev_x = evaluate_method(test["j_ref"], test["j_hat"], test["u"], q_max, k=10, eta=ETA)
    assert ev_m["cand_coverage"] >= 0.92
    assert ev_m["joint_coverage"] < 0.05  # theoretically (0.95)^256 ~ 2e-6
    assert ev_x["joint_coverage"] >= 0.92  # finite-sample target 0.95


def test_optimizers_curse_positive_optimism_bias() -> None:
    rng = np.random.default_rng(999)
    cal = generate_population(rng, 200, 256, rho=0.3, noise_scale=0.05)
    test = generate_population(
        rng, 600, 256, rho=0.3, noise_scale=0.05, model_err_std=0.40, model_err_rho=0.0
    )
    _, q_max = calibrate_both(cal, alpha=ALPHA)
    ev = evaluate_method(
        test["j_ref"], test["j_hat"], test["u"], q_max, k=10, j_star=test["j_star"]
    )
    assert ev["oracle_ref_optimism_bias"] > 0.25
    assert ev["oracle_ref_top1_regret_star"] > 0.20
