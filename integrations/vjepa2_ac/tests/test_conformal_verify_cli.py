"""Tests for Stage 2B Conformal Branch-and-Verify CLI & Rust parity module."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

_VJEPA_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = Path(__file__).resolve().parents[3]
_CLI_PATH = _VJEPA_DIR / "conformal_verify_cli.py"
_ROLLOUT_JSON = _REPO_ROOT / "reports" / "stage1b" / "gb10_jepa_real_rollout.json"

if str(_VJEPA_DIR) not in sys.path:
    sys.path.insert(0, str(_VJEPA_DIR))

from conformal_verify_cli import (  # noqa: E402
    InvalidConfigError,
    PruneAction,
    ShapeOrStrideMismatchError,
    branch_set_nonconformity,
    calibrate_population_quantile,
    diagnose_rollout_artifact,
    evaluate_decision_metrics,
    evaluate_numerical_metrics,
    rank_top_k,
    verify_branch_set,
)


def test_exact_finite_sample_quantile_and_infinite_fallback():
    # n = 4, alpha = 0.1 => ceil(5 * 0.9) = 5 > 4 => q_hat = inf
    s1 = ([1.0, 2.0], [1.1, 2.0], [0.0, 0.0])
    s2 = ([1.0, 2.0], [1.2, 2.0], [0.0, 0.0])
    s3 = ([1.0, 2.0], [1.3, 2.0], [0.0, 0.0])
    s4 = ([1.0, 2.0], [1.4, 2.0], [0.0, 0.0])
    cal_inf = calibrate_population_quantile([s1, s2, s3, s4], alpha=0.1, eta=1.0)
    assert cal_inf["is_infinite"] is True
    assert math.isinf(cal_inf["q_hat"])
    assert cal_inf["num_sets"] == 4
    assert abs(cal_inf["alpha"] - 0.1) < 1e-12
    assert abs(cal_inf["eta"] - 1.0) < 1e-12

    # Infinite quantile forces every candidate to escalate_verify and 0 prunes.
    summary = verify_branch_set(
        cal_inf,
        [10.0, 0.0, -5.0],
        uncertainties=[0.1, 0.2, 0.3],
        top_k=1,
    )
    assert summary["pruned_count"] == 0
    assert summary["kept_count"] == 0
    assert summary["escalated_count"] == 3
    assert summary["incumbent_lower_bound"] == float("-inf")
    for env in summary["envelopes"]:
        assert env["action"] == PruneAction.ESCALATE_VERIFY.value
        assert math.isinf(env["half_width"])
        assert env["lower_bound"] == float("-inf")
        assert env["upper_bound"] == float("inf")

    # n = 9, alpha = 0.2 => ceil(10 * 0.8) = 8 <= 9 => 8th smallest (index 7)
    sets = [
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
    cal = calibrate_population_quantile(sets, alpha=0.2, eta=1.0)
    assert cal["is_infinite"] is False
    assert cal["num_sets"] == 9
    assert len(cal["scores"]) == 9
    assert abs(cal["q_hat"] - 0.8) < 1e-12


def test_valid_keep_prune_escalate_classification():
    # n = 4, alpha = 0.25 => ceil(5 * 0.75) = 4 <= 4 => max score = 0.5
    sets = [
        ([0.0], [0.1]),
        ([0.0], [0.2]),
        ([0.0], [0.3]),
        ([0.0], [0.5]),
    ]
    cal = calibrate_population_quantile(sets, alpha=0.25, eta=1.0)
    assert abs(cal["q_hat"] - 0.5) < 1e-12

    summary = verify_branch_set(cal, [10.0, 8.0, 7.2, 6.0], uncertainties=None, top_k=2)
    assert abs(summary["incumbent_lower_bound"] - 7.5) < 1e-12
    assert summary["envelopes"][0]["action"] == PruneAction.KEEP.value
    assert summary["envelopes"][1]["action"] == PruneAction.KEEP.value
    assert summary["envelopes"][2]["action"] == PruneAction.ESCALATE_VERIFY.value
    assert summary["envelopes"][3]["action"] == PruneAction.PRUNE.value
    assert summary["kept_count"] == 2
    assert summary["escalated_count"] == 1
    assert summary["pruned_count"] == 1


def test_zero_uncertainty_none_stabilized_by_eta():
    eta = 0.25
    score = branch_set_nonconformity([1.0, 2.0], [1.5, 2.0], uncertainties=None, eta=eta)
    assert abs(score - 2.0) < 1e-12

    cal = calibrate_population_quantile([([1.0, 2.0], [1.5, 2.0])] * 3, alpha=0.25, eta=eta)
    assert abs(cal["q_hat"] - 2.0) < 1e-12

    summary = verify_branch_set(cal, [3.0, 1.0], uncertainties=None, top_k=1)
    assert abs(summary["envelopes"][0]["half_width"] - 0.5) < 1e-12
    assert abs(summary["envelopes"][0]["lower_bound"] - 2.5) < 1e-12
    assert abs(summary["envelopes"][0]["upper_bound"] - 3.5) < 1e-12
    assert summary["envelopes"][0]["action"] == PruneAction.KEEP.value
    assert summary["envelopes"][1]["action"] == PruneAction.PRUNE.value


def test_soundness_invariant_covered_implies_zero_pruned_false_negatives():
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
    cal = calibrate_population_quantile(cal_sets, alpha=0.1, eta=0.01)
    assert cal["is_infinite"] is False

    covered_count = 0
    for _ in range(40):
        a_b, r_b, u_b = sample_batch()
        dm = evaluate_decision_metrics(cal, a_b, r_b, uncertainties=u_b, top_k=3)
        if dm["empirical_set_covered"]:
            covered_count += 1
            assert dm["pruned_false_negatives"] == 0
    assert covered_count > 0


def test_separation_of_numerical_and_decision_metrics():
    cal = calibrate_population_quantile([([0.0, 1.0], [0.0, 1.0])] * 19, alpha=0.1, eta=0.1)

    # Case A: tiny numerical error flips top-1
    approx_flip = [1.0001, 1.0000, 0.1]
    ref_flip = [1.0000, 1.0001, 0.1]
    num_flip = evaluate_numerical_metrics(approx_flip, ref_flip)
    dec_flip = evaluate_decision_metrics(cal, approx_flip, ref_flip, None, top_k=1)
    assert num_flip["max_abs_diff"] < 1e-3
    assert dec_flip["top1_flips"] == 1
    assert dec_flip["elite_overlap"] == 0

    # Case B: large affine offset preserves ordering completely
    approx_affine = [100.0, 50.0, 10.0]
    ref_affine = [210.0, 110.0, 30.0]
    num_affine = evaluate_numerical_metrics(approx_affine, ref_affine)
    dec_affine = evaluate_decision_metrics(cal, approx_affine, ref_affine, None, top_k=2)
    assert num_affine["max_abs_diff"] >= 100.0
    assert dec_affine["top1_flips"] == 0
    assert dec_affine["elite_overlap"] == 2

    # Relative diff edge cases matching Rust: 0/0 -> 0.0, nonzero/0 -> +inf
    zero_rel = evaluate_numerical_metrics([0.0], [0.0])
    assert zero_rel["max_rel_diff"] == 0.0
    inf_rel = evaluate_numerical_metrics([1.0], [0.0])
    assert math.isinf(inf_rel["max_rel_diff"])


def test_lowest_index_tie_breaking_matches_rank_top_k():
    top, tied = rank_top_k([1.0, 1.0, 1.0, 0.5], None, top_k=2)
    assert [c["candidate_index"] for c in top] == [0, 1]
    assert tied == 3

    top_nan, _ = rank_top_k([float("nan"), 0.1, 0.2], None, top_k=2)
    assert [c["candidate_index"] for c in top_nan] == [2, 1]


def test_fail_closed_validation_checks():
    valid_set = ([1.0, 2.0], [1.0, 2.0], None)

    with pytest.raises(InvalidConfigError):
        calibrate_population_quantile([], alpha=0.1, eta=0.01)

    for bad_alpha in (0.0, -0.1, 1.0, 1.1, float("nan"), float("inf")):
        with pytest.raises(InvalidConfigError):
            calibrate_population_quantile([valid_set], alpha=bad_alpha, eta=0.01)

    for bad_eta in (0.0, -1e-4, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(InvalidConfigError):
            branch_set_nonconformity([1.0, 2.0], [1.0, 2.0], eta=bad_eta)
        with pytest.raises(InvalidConfigError):
            calibrate_population_quantile([valid_set], alpha=0.1, eta=bad_eta)

    with pytest.raises(InvalidConfigError):
        branch_set_nonconformity([], [], None, eta=0.1)
    with pytest.raises(InvalidConfigError):
        branch_set_nonconformity([float("nan")], [1.0], None, eta=0.1)
    with pytest.raises(InvalidConfigError):
        branch_set_nonconformity([1.0], [float("inf")], None, eta=0.1)
    with pytest.raises(InvalidConfigError):
        branch_set_nonconformity([1.0], [1.0], [-0.01], eta=0.1)
    with pytest.raises(InvalidConfigError):
        branch_set_nonconformity([1.0], [1.0], [float("nan")], eta=0.1)

    with pytest.raises(ShapeOrStrideMismatchError):
        branch_set_nonconformity([1.0, 2.0], [1.0], None, eta=0.1)
    with pytest.raises(ShapeOrStrideMismatchError):
        branch_set_nonconformity([1.0, 2.0], [1.0, 2.0], [0.1], eta=0.1)

    cal = calibrate_population_quantile([valid_set], alpha=0.5, eta=0.1)
    with pytest.raises(InvalidConfigError):
        verify_branch_set(cal, [], None, top_k=1)
    with pytest.raises(InvalidConfigError):
        verify_branch_set(cal, [1.0, 2.0], None, top_k=0)
    with pytest.raises(InvalidConfigError):
        verify_branch_set(cal, [float("inf")], None, top_k=1)
    with pytest.raises(ShapeOrStrideMismatchError):
        verify_branch_set(cal, [1.0, 2.0], [0.1], top_k=1)
    with pytest.raises(InvalidConfigError):
        verify_branch_set(cal, [1.0], [-0.1], top_k=1)

    with pytest.raises(ShapeOrStrideMismatchError):
        evaluate_numerical_metrics([1.0, 2.0], [1.0])
    with pytest.raises(InvalidConfigError):
        evaluate_numerical_metrics([], [])
    with pytest.raises(ShapeOrStrideMismatchError):
        evaluate_decision_metrics(cal, [1.0, 2.0], [1.0], None, top_k=1)
    with pytest.raises(InvalidConfigError):
        evaluate_decision_metrics(cal, [1.0], [float("nan")], None, top_k=1)


def test_real_gb10_rollout_artifact_diagnostic():
    assert _ROLLOUT_JSON.is_file(), f"Missing real rollout artifact: {_ROLLOUT_JSON}"
    diag = diagnose_rollout_artifact(_ROLLOUT_JSON, alpha=0.1, eta=1e-6, top_k=3)

    assert diag["num_calibration_sets"] == 1
    assert diag["num_branches"] == 8
    assert diag["is_infinite"] is True
    assert math.isinf(diag["q_hat"])
    assert diag["min_sets_required_for_finite_q_hat"] == 9

    for norm_name in ("l1", "l2"):
        norm = diag["norms"][norm_name]
        assert norm["top1_flips"] == 0
        assert norm["elite_overlap"] == 3
        assert norm["calibrator_n1"]["is_infinite"] is True
        assert norm["verify_n1"]["all_escalate_verify"] is True
        assert norm["verify_n1"]["pruned_count"] == 0
        assert norm["verify_n1"]["escalated_count"] == 8


def test_cli_self_test_and_input_modes(tmp_path: Path):
    proc = subprocess.run(
        [sys.executable, str(_CLI_PATH), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed["status"] == "ok"
    assert parsed["mode"] == "self_test"
    assert parsed["checks"]["finite_sample_quantile"]["passed"] is True
    assert parsed["checks"]["infinite_q_hat_fallback"]["passed"] is True
    assert parsed["checks"]["soundness_invariant"]["passed"] is True
    assert parsed["checks"]["numerical_vs_decision_separation"]["passed"] is True
    assert parsed["real_rollout_diagnostic"]["present"] is True
    assert parsed["real_rollout_diagnostic"]["is_infinite"] is True

    # Also test --input + --out with a synthetic calibration/verification JSON
    in_file = tmp_path / "verify_input.json"
    out_file = tmp_path / "verify_out.json"
    in_file.write_text(
        json.dumps(
            {
                "calibration_sets": [
                    {"approx_scores": [0.0], "ref_scores": [0.1]},
                    {"approx_scores": [0.0], "ref_scores": [0.2]},
                    {"approx_scores": [0.0], "ref_scores": [0.3]},
                    {"approx_scores": [0.0], "ref_scores": [0.5]},
                ],
                "approx_scores": [10.0, 8.0, 7.2, 6.0],
                "ref_scores": [10.1, 8.1, 7.1, 6.1],
            }
        ),
        encoding="utf-8",
    )
    proc_in = subprocess.run(
        [
            sys.executable,
            str(_CLI_PATH),
            "--input",
            str(in_file),
            "--alpha",
            "0.25",
            "--eta",
            "1.0",
            "--top-k",
            "2",
            "--out",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_in.returncode == 0, proc_in.stderr
    assert out_file.is_file()
    out_data = json.loads(out_file.read_text(encoding="utf-8"))
    assert out_data["status"] == "ok"
    assert out_data["calibrator"]["is_infinite"] is False
    assert abs(out_data["calibrator"]["q_hat"] - 0.5) < 1e-12
    assert out_data["verification"]["pruned_count"] == 1
    assert out_data["decision_metrics"]["pruned_false_negatives"] == 0
