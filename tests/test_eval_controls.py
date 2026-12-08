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


def test_hide_from_model_removes_only_the_prompt_fields(explainer):
    import json as _json
    from src.aml.v3.evaluation import ModelInvestigator, hide_from_model, rules_json_stub
    from src.aml.v3.prompt import messages_for
    case, _ = case_for(explainer)
    full = _json.dumps(messages_for(case))
    no_score = messages_for(hide_from_model(case, ["score"]))[-1]["content"]
    neither = messages_for(hide_from_model(case, ["score", "reasons"]))[-1]["content"]
    score = f"{case.detector.score}"
    assert score in full and score not in no_score and "why_flagged" in no_score
    assert score not in neither and "why_flagged" not in neither and "ev_cycle" in neither
    assert hide_from_model(case, []) is case
    with pytest.raises(ValueError):
        hide_from_model(case, ["evidence"])
    seen = []
    def stub(c, feedback=None):
        seen.append(c.model_input())
        return rules_json_stub()(c, feedback)
    res = run(ModelInvestigator("hidden", stub, hide=("score", "reasons")), [case],
              {case.case_id: {"is_laundering": True, "pattern": "CYCLE"}})[0]
    assert "score" not in seen[0]["detector"] and "why_flagged" not in seen[0]
    # the saved report and the verifier still use the full case
    assert res.report.detector.score == case.detector.score and res.report.why_flagged.detector_explanation
    assert res.attempts[0]["hard"] == [] and res.report.provenance.get("hidden_from_model") == ["score", "reasons"]


def test_dropout_views_are_deterministic_and_mixed():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("bsd", Path(__file__).resolve().parents[1] / "scripts/v3/build_sft_dropout.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ids = [f"train_T{i}" for i in range(4000)]
    views = [mod.view_for(i) for i in ids]
    assert views == [mod.view_for(i) for i in ids]
    share = lambda v: views.count(v) / len(views)
    assert 0.45 < share(()) < 0.55 and 0.2 < share(("score",)) < 0.3 and 0.2 < share(("score", "reasons")) < 0.3
