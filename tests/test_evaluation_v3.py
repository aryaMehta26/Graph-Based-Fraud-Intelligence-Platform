"""Tests for #47: evaluation metrics, bootstrap intervals, investigators and the results file."""
import copy
import json

import numpy as np
import pytest

from test_retrieval import case_for, explainer  # noqa: F401  (fixture)
from src.aml.v3.evaluation import (CaseResult, ModelInvestigator, RulesInvestigator, RunConfig,  # noqa: E402
                                   always_supported_stub, compute_metrics, log_mlflow, rules_json_stub, run,
                                   run_result, _macro_f1)
from src.aml.v3.schemas import ResultsFile, Verification  # noqa: E402
from src.aml.v3.verifier import rules_report  # noqa: E402


def synthetic(explainer, rows):
    """rows: (is_laundering, label_pattern, final_verdict, predicted_pattern)."""
    case, _ = case_for(explainer)
    base = rules_report(case)
    out = []
    for i, (laundering, label, verdict, pattern) in enumerate(rows):
        r = copy.deepcopy(base)
        r.assessment.pattern = pattern
        r.verification = Verification(citations_valid=2, citations_invalid=0, final_verdict=verdict,
                                      flags=["analyst_review_required"] if verdict == "NOT_SUPPORTED" else [])
        out.append(CaseResult(f"c{i}", laundering, label, None, r, [{"attempt": 1, "parsed": True, "hard": []}], 0.01 * (i + 1)))
    return out


def test_rates_and_confusion_by_hand(explainer):
    rows = ([(True, "CYCLE", "SUPPORTED", "CYCLE")] * 6 + [(True, "FAN_IN", "SUPPORTED", "CYCLE")] * 2 +
            [(True, "FAN_IN", "NOT_SUPPORTED", "NONE")] * 2 +
            [(False, None, "NOT_SUPPORTED", "NONE")] * 3 + [(False, None, "SUPPORTED", "CYCLE")] +
            [(False, None, "INSUFFICIENT_EVIDENCE", "NONE")])
    m = compute_metrics(synthetic(explainer, rows), n_boot=200)
    assert m["laundering_kept_supported"].value == pytest.approx(0.8)
    assert m["laundering_dismissed_not_supported"].value == pytest.approx(0.2)
    assert m["false_positives_cleared"].value == pytest.approx(0.6)
    assert m["false_positives_left_supported"].value == pytest.approx(0.2)
    assert m["precision_supported"].value == pytest.approx(8 / 9)
    assert m["balanced_accuracy"].value == pytest.approx(0.7)
    assert m["pattern_accuracy_when_supported"].value == pytest.approx(0.75)
    assert m["analyst_review_rate"].value == pytest.approx(5 / 15)
    assert m["confusion_laundering_SUPPORTED"].value == 8 and m["confusion_legitimate_INSUFFICIENT_EVIDENCE"].value == 1
    assert m["laundering_kept_supported"].n == 10 and m["false_positives_cleared"].n == 5
    assert "target_verdict_accuracy" not in m                     # undefined until #43 targets exist
    for k, metric in m.items():
        if metric.ci_low is not None:
            assert metric.ci_low <= metric.value <= metric.ci_high, k


def test_macro_f1():
    true = np.array(["CYCLE", "CYCLE", "FAN_IN", "FAN_IN"])
    pred = np.array(["CYCLE", "CYCLE", "CYCLE", "NONE"])
    assert _macro_f1(true, pred) == pytest.approx((0.8 + 0.0) / 2)


def test_intervals_narrow_with_more_cases(explainer):
    small = compute_metrics(synthetic(explainer, [(True, "CYCLE", "SUPPORTED", "CYCLE"), (True, "CYCLE", "NOT_SUPPORTED", "NONE")] * 5), n_boot=300)
    large = compute_metrics(synthetic(explainer, [(True, "CYCLE", "SUPPORTED", "CYCLE"), (True, "CYCLE", "NOT_SUPPORTED", "NONE")] * 50), n_boot=300)
    width = lambda m: m["laundering_kept_supported"].ci_high - m["laundering_kept_supported"].ci_low
    assert width(large) < width(small)


def test_investigators_on_the_scenario(explainer):
    case, _ = case_for(explainer)
    labels = {case.case_id: {"is_laundering": True, "pattern": "CYCLE"}}
    rules = run(RulesInvestigator(), [case], labels)[0]
    assert rules.verdict == "SUPPORTED" and rules.report.assessment.pattern == "CYCLE"
    old = run(ModelInvestigator("old", always_supported_stub), [case], labels)[0]
    assert old.verdict == "SUPPORTED" and old.attempts[0]["hard"] == []
    retry = run(ModelInvestigator("retry", rules_json_stub(corrupt_first=1.0)), [case], labels)[0]
    assert len(retry.attempts) == 2 and retry.attempts[0]["hard"] and retry.verdict == "SUPPORTED"
    m = compute_metrics([rules, retry], n_boot=50)
    assert m["retry_rate"].value == 0.5 and m["first_attempt_pass_rate"].value == 0.5
    assert m["failed_verification_rate"].value == 0.0


def test_run_result_goes_into_a_valid_results_file(explainer, tmp_path):
    results = synthetic(explainer, [(True, "CYCLE", "SUPPORTED", "CYCLE"), (False, None, "NOT_SUPPORTED", "NONE")] * 3)
    cfg = RunConfig(name="A_val", split="val", variant="A", investigator="rules")
    rr = run_result(cfg, results, compute_metrics(results, n_boot=50), "sha256:ids", "abc123")
    rf = ResultsFile(created_at="2026-11-29T00:00:00", runs=[rr])
    assert rf.validate() == []
    assert ResultsFile.from_json(rf.to_json()) == rf
    path = tmp_path / "reports.jsonl"
    path.write_text("{}\n")
    mlflow = pytest.importorskip("mlflow")
    run_id = log_mlflow(cfg, rr, [path], f"sqlite:///{tmp_path / 'mlflow.db'}", experiment="test-eval")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    got = mlflow.get_run(run_id)
    assert got.data.metrics["laundering_kept_supported"] == 1.0 and got.data.params["variant"] == "A"
    assert "false_positives_cleared_ci_low" in got.data.metrics


def test_parallel_run_matches_sequential(explainer):
    from test_retrieval import store
    s = store()
    cases = [case_for(explainer, s=s, alert=r)[0] for r in (17, 14, 4, 9, 8)]
    labels = {c.case_id: {"is_laundering": i % 2 == 0, "pattern": None} for i, c in enumerate(cases)}
    inv = ModelInvestigator("stub", rules_json_stub())
    seq = run(inv, cases, labels)
    par = run(inv, cases, labels, workers=4)
    assert [r.case_id for r in par] == [c.case_id for c in cases]
    assert [r.report.to_dict() for r in par] == [r.report.to_dict() for r in seq]
