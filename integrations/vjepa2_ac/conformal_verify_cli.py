#!/usr/bin/env python3
"""Stage 2B Population-Level Conformal Branch-and-Verify CLI & parity module.

Pure-Python (stdlib-only) mirror of ``crates/branchrt-sched/src/conformal.rs``
and ``rank_top_k`` lowest-index tie-breaking from
``crates/branchrt-sched/src/rank.rs``.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from enum import Enum
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any


class ConformalError(ValueError):
    """Base fail-closed error for conformal calibration and verification."""

    code: str = "CONFORMAL_ERROR"


class InvalidConfigError(ConformalError):
    """Raised when configuration parameters or score values are invalid."""

    code = "INVALID_CONFIG"


class ShapeOrStrideMismatchError(ConformalError):
    """Raised when paired score or uncertainty sequences differ in length."""

    code = "SHAPE_OR_STRIDE_MISMATCH"


class PruneAction(str, Enum):
    """Action assigned to a candidate by Conformal Branch-and-Verify."""

    KEEP = "keep"
    PRUNE = "prune"
    ESCALATE_VERIFY = "escalate_verify"


def _is_valid_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_eta(eta: float) -> float:
    if not _is_valid_number(eta):
        raise InvalidConfigError(f"eta must be finite and > 0.0, got {eta!r}")
    eta_f64 = float(eta)
    if not math.isfinite(eta_f64) or eta_f64 <= 0.0:
        raise InvalidConfigError(f"eta must be finite and > 0.0, got {eta}")
    return eta_f64


def _validate_alpha(alpha: float) -> float:
    if not _is_valid_number(alpha):
        raise InvalidConfigError(f"alpha must be finite and in (0.0, 1.0), got {alpha!r}")
    alpha_f64 = float(alpha)
    if not math.isfinite(alpha_f64) or alpha_f64 <= 0.0 or alpha_f64 >= 1.0:
        raise InvalidConfigError(
            f"alpha must be finite and in (0.0, 1.0), got {alpha}"
        )
    return alpha_f64


def _validate_scores(scores: Sequence[float], label: str) -> list[float]:
    if isinstance(scores, (str, bytes)) or not isinstance(scores, Sequence):
        raise InvalidConfigError(f"{label} must be a non-empty sequence of finite floats")
    if len(scores) == 0:
        raise InvalidConfigError(f"{label} must be non-empty")
    out: list[float] = []
    for i, score in enumerate(scores):
        if not _is_valid_number(score):
            raise InvalidConfigError(f"{label}[{i}] must be finite, got {score!r}")
        score_f64 = float(score)
        if not math.isfinite(score_f64):
            raise InvalidConfigError(f"{label}[{i}] must be finite, got {score}")
        out.append(score_f64)
    return out


def _validate_pair_lengths(approx_len: int, other_len: int, other_label: str) -> None:
    if other_len != approx_len:
        raise ShapeOrStrideMismatchError(
            f"{other_label} len {other_len} != approx_scores len {approx_len}"
        )


def _validate_uncertainties(
    uncertainties: Sequence[float] | None,
    expected_len: int,
) -> list[float] | None:
    if uncertainties is None:
        return None
    if isinstance(uncertainties, (str, bytes)) or not isinstance(uncertainties, Sequence):
        raise InvalidConfigError("uncertainties must be a sequence of finite floats >= 0.0")
    _validate_pair_lengths(expected_len, len(uncertainties), "uncertainties")
    out: list[float] = []
    for i, u_i in enumerate(uncertainties):
        if not _is_valid_number(u_i):
            raise InvalidConfigError(
                f"uncertainties[{i}] must be finite and >= 0.0, got {u_i!r}"
            )
        u_f64 = float(u_i)
        if not math.isfinite(u_f64) or u_f64 < 0.0:
            raise InvalidConfigError(
                f"uncertainties[{i}] must be finite and >= 0.0, got {u_i}"
            )
        out.append(u_f64)
    return out


def _unpack_calibration_set(
    item: Any,
) -> tuple[Sequence[float], Sequence[float], Sequence[float] | None]:
    if isinstance(item, Mapping):
        if "approx_scores" not in item or "ref_scores" not in item:
            raise InvalidConfigError(
                "calibration set mapping must contain 'approx_scores' and 'ref_scores'"
            )
        return (
            item["approx_scores"],
            item["ref_scores"],
            item.get("uncertainties", None),
        )
    if isinstance(item, tuple) or isinstance(item, list):
        if len(item) == 2:
            return item[0], item[1], None
        if len(item) == 3:
            return item[0], item[1], item[2]
        raise InvalidConfigError(
            f"calibration set tuple must have 2 or 3 elements, got {len(item)}"
        )
    if hasattr(item, "approx_scores") and hasattr(item, "ref_scores"):
        return (
            item.approx_scores,
            item.ref_scores,
            getattr(item, "uncertainties", None),
        )
    raise InvalidConfigError(f"unsupported calibration set type: {type(item).__name__}")


def _float_bits(x: float) -> bytes:
    return struct.pack("!d", float(x))


def rank_top_k(
    scores: Sequence[float],
    uncertainties: Sequence[float] | None = None,
    top_k: int = 3,
) -> tuple[list[dict[str, Any]], int]:
    """Select top-k candidates by score descending with lowest-index tie-breaking.

    Matches ``branchrt-sched::rank_top_k``: total order on
    ``(score desc, candidate_index asc)`` with NaNs sorting last.
    """
    if isinstance(scores, (str, bytes)) or not isinstance(scores, Sequence):
        raise InvalidConfigError("scores must be a sequence")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
        raise InvalidConfigError(f"top_k must be a non-negative integer, got {top_k!r}")

    if uncertainties is not None:
        if isinstance(uncertainties, (str, bytes)) or not isinstance(uncertainties, Sequence):
            raise InvalidConfigError("uncertainties must be a sequence")
        _validate_pair_lengths(len(scores), len(uncertainties), "uncertainties")

    ranked: list[dict[str, Any]] = []
    for i, raw_score in enumerate(scores):
        if not _is_valid_number(raw_score):
            raise InvalidConfigError(f"scores[{i}] must be numeric, got {raw_score!r}")
        score_f64 = float(raw_score)
        unc_val: float | None = None
        if uncertainties is not None:
            raw_u = uncertainties[i]
            if not _is_valid_number(raw_u):
                raise InvalidConfigError(
                    f"uncertainties[{i}] must be numeric, got {raw_u!r}"
                )
            unc_val = float(raw_u)
        ranked.append(
            {
                "candidate_index": i,
                "score": score_f64,
                "uncertainty": unc_val,
            }
        )

    ranked.sort(
        key=lambda r: (
            math.isnan(r["score"]),
            0.0 if math.isnan(r["score"]) else -r["score"],
            r["candidate_index"],
        )
    )

    if 0 < top_k <= len(ranked):
        cutoff_bits = _float_bits(ranked[top_k - 1]["score"])
        num_tied_at_cutoff = sum(
            1 for r in ranked if _float_bits(r["score"]) == cutoff_bits
        )
    else:
        num_tied_at_cutoff = 0

    return ranked[:top_k], num_tied_at_cutoff


def branch_set_nonconformity(
    approx_scores: Sequence[float],
    ref_scores: Sequence[float],
    uncertainties: Sequence[float] | None = None,
    eta: float = 1e-6,
) -> float:
    """Compute population-level nonconformity score for a calibration branch set.

    ``S_j = max_i |ref_i - approx_i| / (u_i + eta)`` computed in float64.
    """
    eta_f64 = _validate_eta(eta)
    approx_list = _validate_scores(approx_scores, "approx_scores")
    _validate_pair_lengths(len(approx_list), len(ref_scores), "ref_scores")
    ref_list = _validate_scores(ref_scores, "ref_scores")
    unc_list = _validate_uncertainties(uncertainties, len(approx_list))

    max_score = 0.0
    for i, (approx, ref_score) in enumerate(zip(approx_list, ref_list)):
        u_i = 0.0 if unc_list is None else unc_list[i]
        abs_diff = abs(ref_score - approx)
        score = abs_diff / (u_i + eta_f64)
        if score > max_score:
            max_score = score
    return max_score


def calibrate_population_quantile(
    calibration_sets: Sequence[Any],
    alpha: float = 0.1,
    eta: float = 1e-6,
) -> dict[str, Any]:
    """Fit a population-level conformal calibrator over exchangeable branch sets.

    Computes ``rank_1based = ceil((n + 1) * (1 - alpha))``. When
    ``rank_1based > n``, ``q_hat`` is set to ``float('inf')`` so runtime
    verification fails conservative and escalates every candidate to
    ``escalate_verify`` with zero unsafe pruning.
    """
    alpha_f64 = _validate_alpha(alpha)
    eta_f64 = _validate_eta(eta)
    if isinstance(calibration_sets, (str, bytes)) or not isinstance(
        calibration_sets, Sequence
    ):
        raise InvalidConfigError("calibration sets must be a non-empty sequence")
    if len(calibration_sets) == 0:
        raise InvalidConfigError("calibration sets must be non-empty")

    scores: list[float] = []
    for item in calibration_sets:
        approx, ref, unc = _unpack_calibration_set(item)
        scores.append(branch_set_nonconformity(approx, ref, unc, eta=eta_f64))
    scores.sort()

    n = len(scores)
    rank_1based = math.ceil((n + 1) * (1.0 - alpha_f64))
    if rank_1based > n:
        q_hat = float("inf")
    else:
        q_hat = scores[max(0, rank_1based - 1)]

    return {
        "alpha": alpha_f64,
        "eta": eta_f64,
        "q_hat": q_hat,
        "num_sets": n,
        "is_infinite": math.isinf(q_hat),
        "scores": scores,
    }


def _extract_calibrator_params(calibrator: Mapping[str, Any]) -> tuple[float, float]:
    if not isinstance(calibrator, Mapping):
        raise InvalidConfigError("calibrator must be a mapping")
    if "q_hat" not in calibrator or "eta" not in calibrator:
        raise InvalidConfigError("calibrator must contain 'q_hat' and 'eta'")
    eta_f64 = _validate_eta(calibrator["eta"])
    raw_q = calibrator["q_hat"]
    if not _is_valid_number(raw_q):
        raise InvalidConfigError(f"calibrator q_hat must be numeric, got {raw_q!r}")
    q_hat = float(raw_q)
    if math.isnan(q_hat) or q_hat < 0.0:
        raise InvalidConfigError(f"calibrator q_hat must be >= 0.0 or +inf, got {q_hat}")
    return q_hat, eta_f64


def verify_branch_set(
    calibrator: Mapping[str, Any],
    approx_scores: Sequence[float],
    uncertainties: Sequence[float] | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Evaluate simultaneous conformal error envelopes and classify candidates.

    When ``q_hat`` is infinite (``n`` too small for finite-sample coverage at
    ``alpha``), every candidate receives ``half_width = inf``,
    ``lower_bound = -inf``, ``upper_bound = inf``, and action
    ``escalate_verify`` (zero unsafe pruning).
    """
    q_hat, eta_f64 = _extract_calibrator_params(calibrator)
    approx_list = _validate_scores(approx_scores, "approx_scores")
    unc_list = _validate_uncertainties(uncertainties, len(approx_list))
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise InvalidConfigError("top_k must be >= 1")

    raw_bounds: list[tuple[float, float, float, float]] = []
    finite_lbs: list[float] = []
    q_is_inf = math.isinf(q_hat)

    for i, approx in enumerate(approx_list):
        u_i = 0.0 if unc_list is None else unc_list[i]
        if q_is_inf:
            half_width = float("inf")
            lower_bound = float("-inf")
            upper_bound = float("inf")
        else:
            scale = u_i + eta_f64
            half_width = q_hat * scale
            lower_bound = approx - half_width
            upper_bound = approx + half_width
        if math.isfinite(lower_bound):
            finite_lbs.append(lower_bound)
        raw_bounds.append((approx, lower_bound, upper_bound, half_width))

    if not finite_lbs:
        incumbent_lower_bound = float("-inf")
    else:
        finite_lbs.sort(reverse=True)
        kth = min(top_k, len(finite_lbs))
        incumbent_lower_bound = finite_lbs[kth - 1]

    envelopes: list[dict[str, Any]] = []
    pruned_count = 0
    kept_count = 0
    escalated_count = 0
    incumbent_finite = math.isfinite(incumbent_lower_bound)

    for i, (approx_score, lower_bound, upper_bound, half_width) in enumerate(raw_bounds):
        if (
            not math.isfinite(lower_bound)
            or not math.isfinite(upper_bound)
            or not incumbent_finite
        ):
            action = PruneAction.ESCALATE_VERIFY
        elif upper_bound < incumbent_lower_bound:
            action = PruneAction.PRUNE
        elif lower_bound >= incumbent_lower_bound:
            action = PruneAction.KEEP
        else:
            action = PruneAction.ESCALATE_VERIFY

        if action is PruneAction.PRUNE:
            pruned_count += 1
        elif action is PruneAction.KEEP:
            kept_count += 1
        else:
            escalated_count += 1

        envelopes.append(
            {
                "candidate_index": i,
                "approx_score": approx_score,
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
                "half_width": half_width,
                "action": action.value,
            }
        )

    return {
        "envelopes": envelopes,
        "incumbent_lower_bound": incumbent_lower_bound,
        "pruned_count": pruned_count,
        "kept_count": kept_count,
        "escalated_count": escalated_count,
    }


def evaluate_numerical_metrics(
    approx_scores: Sequence[float],
    ref_scores: Sequence[float],
) -> dict[str, float]:
    """Evaluate pure numerical parity metrics between approx and ref scores."""
    approx_list = _validate_scores(approx_scores, "approx_scores")
    _validate_pair_lengths(len(approx_list), len(ref_scores), "ref_scores")
    ref_list = _validate_scores(ref_scores, "ref_scores")

    max_abs_diff = 0.0
    sum_abs_diff = 0.0
    max_rel_diff = 0.0

    for approx, ref_score in zip(approx_list, ref_list):
        abs_diff = abs(approx - ref_score)
        if abs_diff > max_abs_diff:
            max_abs_diff = abs_diff
        sum_abs_diff += abs_diff

        if abs_diff == 0.0:
            rel_diff = 0.0
        elif ref_score == 0.0:
            rel_diff = float("inf")
        else:
            rel_diff = abs_diff / abs(ref_score)
        if rel_diff > max_rel_diff:
            max_rel_diff = rel_diff

    mean_abs_diff = sum_abs_diff / float(len(approx_list))
    return {
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "max_rel_diff": max_rel_diff,
    }


def evaluate_decision_metrics(
    calibrator: Mapping[str, Any],
    approx_scores: Sequence[float],
    ref_scores: Sequence[float],
    uncertainties: Sequence[float] | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Evaluate planning decision metrics and empirical conformal coverage."""
    approx_list = _validate_scores(approx_scores, "approx_scores")
    _validate_pair_lengths(len(approx_list), len(ref_scores), "ref_scores")
    ref_list = _validate_scores(ref_scores, "ref_scores")

    summary = verify_branch_set(calibrator, approx_list, uncertainties, top_k=top_k)
    effective_k = min(top_k, len(approx_list))

    approx_top, _ = rank_top_k(approx_list, None, effective_k)
    ref_top, _ = rank_top_k(ref_list, None, effective_k)

    top1_flips = 1 if approx_top[0]["candidate_index"] != ref_top[0]["candidate_index"] else 0

    in_ref_top = {c["candidate_index"] for c in ref_top}
    elite_overlap = sum(
        1 for c in approx_top if c["candidate_index"] in in_ref_top
    )

    empirical_set_covered = all(
        env["lower_bound"] <= ref_score <= env["upper_bound"]
        for env, ref_score in zip(summary["envelopes"], ref_list)
    )

    pruned_false_negatives = sum(
        1
        for env in summary["envelopes"]
        if env["action"] == PruneAction.PRUNE.value
        and env["candidate_index"] in in_ref_top
    )

    return {
        "top1_flips": top1_flips,
        "top_k": effective_k,
        "elite_overlap": elite_overlap,
        "empirical_set_covered": empirical_set_covered,
        "pruned_false_negatives": pruned_false_negatives,
    }


def _min_sets_for_finite_quantile(alpha: float) -> int:
    alpha_f64 = _validate_alpha(alpha)
    n = 1
    while math.ceil((n + 1) * (1.0 - alpha_f64)) > n:
        n += 1
    return n


def diagnose_rollout_artifact(
    artifact_path: Path | str,
    alpha: float = 0.1,
    eta: float = 1e-6,
    top_k: int = 3,
) -> dict[str, Any]:
    """Read-only Stage 2B conformal diagnostic on a Stage 1B rollout JSON report."""
    path = Path(artifact_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if "decision_invariance_bf16_vs_fp32" not in data:
        raise InvalidConfigError(
            f"{path} missing 'decision_invariance_bf16_vs_fp32' block"
        )

    decision = data["decision_invariance_bf16_vs_fp32"]
    num_branches = int(decision["num_branches"])
    artifact_top_k = int(decision["top_k"])
    min_n = _min_sets_for_finite_quantile(alpha)

    norms: dict[str, Any] = {}
    for norm_name in ("l1", "l2"):
        if norm_name not in decision:
            continue
        block = decision[norm_name]
        max_abs_diff = float(block["score_max_abs_diff"])
        fp32_top1_idx = int(block["fp32_top1_idx"])
        bf16_top1_idx = int(block["bf16_top1_idx"])
        top1_flips = 0 if fp32_top1_idx == bf16_top1_idx else 1
        fp32_elite = [int(i) for i in block["fp32_elite"]]
        bf16_elite = [int(i) for i in block["bf16_elite"]]
        elite_overlap = len(set(fp32_elite) & set(bf16_elite))

        cal_n1 = calibrate_population_quantile(
            [([0.0], [max_abs_diff])],
            alpha=alpha,
            eta=eta,
        )
        verify_n1 = verify_branch_set(
            cal_n1,
            [0.0] * num_branches,
            uncertainties=None,
            top_k=top_k,
        )
        norms[norm_name] = {
            "max_abs_diff": max_abs_diff,
            "fp32_top1_idx": fp32_top1_idx,
            "bf16_top1_idx": bf16_top1_idx,
            "top1_flips": top1_flips,
            "top_k": artifact_top_k,
            "elite_overlap": elite_overlap,
            "fp32_elite": fp32_elite,
            "bf16_elite": bf16_elite,
            "calibrator_n1": cal_n1,
            "verify_n1": {
                "incumbent_lower_bound": verify_n1["incumbent_lower_bound"],
                "pruned_count": verify_n1["pruned_count"],
                "kept_count": verify_n1["kept_count"],
                "escalated_count": verify_n1["escalated_count"],
                "all_escalate_verify": verify_n1["escalated_count"] == num_branches
                and verify_n1["pruned_count"] == 0,
            },
        }

    is_infinite = all(entry["calibrator_n1"]["is_infinite"] for entry in norms.values())
    return {
        "mode": "rollout_artifact_diagnostic",
        "artifact_path": str(path),
        "num_calibration_sets": 1,
        "num_branches": num_branches,
        "artifact_top_k": artifact_top_k,
        "alpha": _validate_alpha(alpha),
        "eta": _validate_eta(eta),
        "min_sets_required_for_finite_q_hat": min_n,
        "is_infinite": is_infinite,
        "q_hat": float("inf") if is_infinite else None,
        "latent_max_abs_diff": float(decision.get("latent_max_abs_diff", 0.0)),
        "latent_mean_abs_diff": float(decision.get("latent_mean_abs_diff", 0.0)),
        "norms": norms,
        "honest_conformal_status": (
            f"n=1 rollout artifact is too small for finite-sample conformal coverage "
            f"at alpha={alpha} (requires n>={min_n}); q_hat=inf forces all "
            f"{num_branches} candidates to escalate_verify with zero unsafe pruning."
        ),
    }


def _default_rollout_artifact_path() -> Path:
    return (
        Path(__file__).resolve().parents[2]
        / "reports"
        / "stage1b"
        / "gb10_jepa_real_rollout.json"
    )


def _json_safe(obj: Any) -> Any:
    """Convert non-finite floats to RFC-8259 JSON strings for CLI output."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return "nan"
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return obj
    if isinstance(obj, Enum):
        return _json_safe(obj.value)
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def run_self_test(
    rollout_artifact_path: Path | str | None = None,
    alpha: float = 0.1,
    eta: float = 1e-6,
    top_k: int = 3,
) -> dict[str, Any]:
    """Run Stage 2B conformal parity self-tests and optional artifact check."""
    # 1. Exact finite-sample quantile & infinite fallback
    s1 = ([1.0, 2.0], [1.1, 2.0], [0.0, 0.0])
    s2 = ([1.0, 2.0], [1.2, 2.0], [0.0, 0.0])
    s3 = ([1.0, 2.0], [1.3, 2.0], [0.0, 0.0])
    s4 = ([1.0, 2.0], [1.4, 2.0], [0.0, 0.0])
    cal_inf = calibrate_population_quantile([s1, s2, s3, s4], alpha=0.1, eta=1.0)
    assert cal_inf["is_infinite"] is True
    assert math.isinf(cal_inf["q_hat"])
    summary_inf = verify_branch_set(
        cal_inf, [10.0, 0.0, -5.0], uncertainties=[0.1, 0.2, 0.3], top_k=1
    )
    assert summary_inf["pruned_count"] == 0
    assert summary_inf["kept_count"] == 0
    assert summary_inf["escalated_count"] == 3
    assert summary_inf["incumbent_lower_bound"] == float("-inf")
    assert all(
        env["action"] == PruneAction.ESCALATE_VERIFY.value
        for env in summary_inf["envelopes"]
    )

    nine_sets = [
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
    cal_fin = calibrate_population_quantile(nine_sets, alpha=0.2, eta=1.0)
    assert cal_fin["is_infinite"] is False
    assert abs(cal_fin["q_hat"] - 0.8) < 1e-12

    # 2. Keep / Prune / EscalateVerify classification
    cal_kpe = calibrate_population_quantile(
        [([0.0], [0.1]), ([0.0], [0.2]), ([0.0], [0.3]), ([0.0], [0.5])],
        alpha=0.25,
        eta=1.0,
    )
    assert abs(cal_kpe["q_hat"] - 0.5) < 1e-12
    summary_kpe = verify_branch_set(cal_kpe, [10.0, 8.0, 7.2, 6.0], None, top_k=2)
    assert abs(summary_kpe["incumbent_lower_bound"] - 7.5) < 1e-12
    assert [e["action"] for e in summary_kpe["envelopes"]] == [
        PruneAction.KEEP.value,
        PruneAction.KEEP.value,
        PruneAction.ESCALATE_VERIFY.value,
        PruneAction.PRUNE.value,
    ]

    # 3. Soundness invariant: empirical_set_covered => pruned_false_negatives == 0
    seed = 0x5EED_C0DE_1234_5678
    mask64 = (1 << 64) - 1

    def next_unit() -> float:
        nonlocal seed
        seed = (seed * 6364136223846793005 + 1) & mask64
        bits = (seed >> 40) / float(1 << 24)
        return bits * 2.0 - 1.0

    def sample_batch(batch_len: int = 8) -> tuple[list[float], list[float], list[float]]:
        a_list: list[float] = []
        r_list: list[float] = []
        u_list: list[float] = []
        for idx in range(batch_len):
            base = float(idx) * 1.5
            unc = 0.05 + abs(next_unit()) * 0.25
            noise = next_unit() * (unc + 0.01) * 0.8
            a_list.append(base)
            r_list.append(base + noise)
            u_list.append(unc)
        return a_list, r_list, u_list

    cal_sets = [sample_batch() for _ in range(29)]
    cal_sound = calibrate_population_quantile(cal_sets, alpha=0.1, eta=0.01)
    assert cal_sound["is_infinite"] is False
    covered_count = 0
    for _ in range(40):
        a_b, r_b, u_b = sample_batch()
        dm = evaluate_decision_metrics(cal_sound, a_b, r_b, uncertainties=u_b, top_k=3)
        if dm["empirical_set_covered"]:
            covered_count += 1
            assert dm["pruned_false_negatives"] == 0
    assert covered_count > 0

    # 4. Numerical vs decision separation
    cal_sep = calibrate_population_quantile([([0.0, 1.0], [0.0, 1.0])] * 19, alpha=0.1, eta=0.1)
    approx_flip = [1.0001, 1.0000, 0.1]
    ref_flip = [1.0000, 1.0001, 0.1]
    num_flip = evaluate_numerical_metrics(approx_flip, ref_flip)
    dec_flip = evaluate_decision_metrics(cal_sep, approx_flip, ref_flip, None, top_k=1)
    assert num_flip["max_abs_diff"] < 1e-3
    assert dec_flip["top1_flips"] == 1
    assert dec_flip["elite_overlap"] == 0

    approx_affine = [100.0, 50.0, 10.0]
    ref_affine = [210.0, 110.0, 30.0]
    num_affine = evaluate_numerical_metrics(approx_affine, ref_affine)
    dec_affine = evaluate_decision_metrics(cal_sep, approx_affine, ref_affine, None, top_k=2)
    assert num_affine["max_abs_diff"] >= 100.0
    assert dec_affine["top1_flips"] == 0
    assert dec_affine["elite_overlap"] == 2

    # 5. Lowest-index tie-breaking
    top_tied, num_tied = rank_top_k([1.0, 1.0, 1.0, 0.5], None, top_k=2)
    assert [c["candidate_index"] for c in top_tied] == [0, 1]
    assert num_tied == 3

    # 6. Read-only diagnostic on real rollout artifact if present
    target_path = (
        Path(rollout_artifact_path)
        if rollout_artifact_path is not None
        else _default_rollout_artifact_path()
    )
    if target_path.is_file():
        rollout_diag: dict[str, Any] = {
            "present": True,
            **diagnose_rollout_artifact(target_path, alpha=alpha, eta=eta, top_k=top_k),
        }
    else:
        rollout_diag = {
            "present": False,
            "artifact_path": str(target_path),
        }

    return {
        "status": "ok",
        "mode": "self_test",
        "checks": {
            "finite_sample_quantile": {
                "passed": True,
                "n9_alpha0_2_q_hat": cal_fin["q_hat"],
            },
            "infinite_q_hat_fallback": {
                "passed": True,
                "n4_alpha0_1_is_infinite": cal_inf["is_infinite"],
                "escalated_count": summary_inf["escalated_count"],
                "pruned_count": summary_inf["pruned_count"],
            },
            "keep_prune_escalate": {
                "passed": True,
                "incumbent_lower_bound": summary_kpe["incumbent_lower_bound"],
                "actions": [e["action"] for e in summary_kpe["envelopes"]],
            },
            "soundness_invariant": {
                "passed": True,
                "covered_count": covered_count,
                "tested_sets": 40,
                "pruned_false_negatives_when_covered": 0,
            },
            "numerical_vs_decision_separation": {
                "passed": True,
                "tiny_delta_top1_flips": dec_flip["top1_flips"],
                "affine_offset_max_abs_diff": num_affine["max_abs_diff"],
                "affine_offset_top1_flips": dec_affine["top1_flips"],
            },
            "lowest_index_tie_breaking": {
                "passed": True,
                "selected_indices": [c["candidate_index"] for c in top_tied],
                "num_tied_at_cutoff": num_tied,
            },
        },
        "real_rollout_diagnostic": rollout_diag,
    }


def _run_input_file(
    input_path: Path,
    alpha: float,
    eta: float,
    top_k: int,
) -> dict[str, Any]:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise InvalidConfigError("input JSON root must be an object")

    if "decision_invariance_bf16_vs_fp32" in payload and "calibration_sets" not in payload:
        return diagnose_rollout_artifact(input_path, alpha=alpha, eta=eta, top_k=top_k)

    if "calibration_sets" not in payload:
        raise InvalidConfigError(
            "input JSON must contain 'calibration_sets' or 'decision_invariance_bf16_vs_fp32'"
        )

    calibrator = calibrate_population_quantile(
        payload["calibration_sets"],
        alpha=alpha,
        eta=eta,
    )
    result: dict[str, Any] = {
        "status": "ok",
        "mode": "conformal_verify",
        "input_path": str(input_path),
        "calibrator": calibrator,
    }

    verify_block = payload.get("verify_set", payload)
    if isinstance(verify_block, Mapping) and "approx_scores" in verify_block:
        approx_scores = verify_block["approx_scores"]
        uncertainties = verify_block.get("uncertainties", None)
        result["verification"] = verify_branch_set(
            calibrator,
            approx_scores,
            uncertainties=uncertainties,
            top_k=top_k,
        )
        if "ref_scores" in verify_block:
            ref_scores = verify_block["ref_scores"]
            result["numerical_metrics"] = evaluate_numerical_metrics(
                approx_scores, ref_scores
            )
            result["decision_metrics"] = evaluate_decision_metrics(
                calibrator,
                approx_scores,
                ref_scores,
                uncertainties=uncertainties,
                top_k=top_k,
            )

    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 2B Conformal Branch-and-Verify CLI (stdlib-only Rust parity)."
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in conformal parity checks and optional real rollout diagnostic.",
    )
    mode_group.add_argument(
        "--input",
        type=Path,
        default=None,
        metavar="JSON_PATH",
        help="Path to calibration/verification JSON or Stage 1B rollout JSON.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.1,
        help="Miscoverage level alpha in (0, 1) (default: 0.1).",
    )
    parser.add_argument(
        "--eta",
        type=float,
        default=1e-6,
        help="Denominator stabilizer eta > 0 (default: 1e-6).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Top-k cutoff for Branch-and-Verify and decision metrics (default: 3).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="OUT_PATH",
        help="Optional output JSON path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.self_test:
            output = run_self_test(alpha=args.alpha, eta=args.eta, top_k=args.top_k)
        else:
            output = _run_input_file(
                args.input,
                alpha=args.alpha,
                eta=args.eta,
                top_k=args.top_k,
            )
    except (ConformalError, FileNotFoundError, json.JSONDecodeError, OSError) as exc:
        err_payload = {
            "status": "error",
            "error_type": type(exc).__name__,
            "detail": str(exc),
        }
        print(json.dumps(err_payload, indent=2), file=sys.stderr)
        return 1

    serialized = json.dumps(_json_safe(output), indent=2, allow_nan=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
