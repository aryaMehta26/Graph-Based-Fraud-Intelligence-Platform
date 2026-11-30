"""Score-only control, threshold fitting and the visible-pattern metric."""
import copy

import numpy as np
import pytest

from test_retrieval import case_for, explainer  # noqa: F401  (fixture)
from src.aml.v3.evaluation import CaseResult, ScoreOnlyInvestigator, compute_metrics, fit_score_thresholds, run  # noqa: E402
from src.aml.v3.targets import eval_targets, target_output  # noqa: E402


def test_fit_score_thresholds_recovers_clean_cutoffs():
    s = np.r_[np.linspace(0.70, 0.79, 30), np.linspace(0.80, 0.89, 30), np.linspace(0.90, 0.99, 30)]
    t = ["NOT_SUPPORTED"] * 30 + ["INSUFFICIENT_EVIDENCE"] * 30 + ["SUPPORTED"] * 30
    low, high, acc = fit_score_thresholds(s, t)
    assert acc == 1.0 and 0.79 < low <= 0.80 and 0.89 < high <= 0.90


def test_score_only_uses_nothing_but_the_score(explainer):
    case, _ = case_for(explainer)
    score = case.detector.score
    labels = {case.case_id: {"is_laundering": True, "pattern": "CYCLE"}}
    high = run(ScoreOnlyInvestigator(score - 0.01, score - 0.01), [case], labels)[0]
    low = run(ScoreOnlyInvestigator(score + 0.01, score + 0.01), [case], labels)[0]
    mid = run(ScoreOnlyInvestigator(score - 0.01, score + 0.01), [case], labels)[0]
    assert high.report.assessment.verdict == "SUPPORTED"
    assert low.report.assessment.verdict == "NOT_SUPPORTED" and low.report.assessment.pattern == "NONE"
    assert mid.report.assessment.verdict == "INSUFFICIENT_EVIDENCE"
    assert high.report.verification is not None and high.attempts[0]["hard"] == []


def test_eval_targets_match_the_sft_answers(explainer):
    case, _ = case_for(explainer)
    for laundering, pattern in ((True, "CYCLE"), (True, None), (False, None), (True, "FAN_OUT")):
        out, verdict, reason = target_output(case, laundering, pattern)
        t = eval_targets(case, laundering, pattern)
        assert (t["target_verdict"], t["target_pattern"], t["rubric_reason"]) == (verdict, out["assessment"]["pattern"], reason)


def test_visible_pattern_accuracy_counts_only_cases_both_call_supported(explainer):
    case, _ = case_for(explainer)
    inv = ScoreOnlyInvestigator(0.0, 0.0)
    base = run(inv, [case], {case.case_id: {"is_laundering": True, "pattern": None}})[0]
    rows = []
    for i, (target_v, target_p, pred_p) in enumerate([("SUPPORTED", "CYCLE", "CYCLE"), ("SUPPORTED", "FAN_IN", "CYCLE"),
                                                      ("INSUFFICIENT_EVIDENCE", "NONE", "CYCLE")]):
        r = copy.deepcopy(base.report)
        r.assessment.pattern = pred_p
        rows.append(CaseResult(f"c{i}", True, "GATHER_SCATTER", target_v, r, base.attempts, 0.1, target_p))
    m = compute_metrics(rows, n_boot=20)
    assert m["visible_pattern_accuracy"].value == pytest.approx(0.5) and m["visible_pattern_accuracy"].n == 2
    assert m["pattern_accuracy_when_supported"].value == 0.0
    assert m["target_verdict_accuracy"].value == pytest.approx(2 / 3)
