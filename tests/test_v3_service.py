"""Dashboard service for the v3 investigator: dev cases with labels, blind replay cases, rules on demand."""
import pytest

from test_retrieval import case_for, explainer  # noqa: F401  (fixture)
from src.aml.v3.service import V3Service, _alert_key  # noqa: E402
from src.aml.v3.targets import eval_targets  # noqa: E402


def service_with(explainer, tmp_path):
    case, _ = case_for(explainer)
    s = V3Service(tmp_path, tmp_path, llm_backend="")
    s._dev = {case.case_id: case}
    s._labels = {case.case_id: {"case_id": case.case_id, "is_laundering": True, "pattern": "CYCLE"}}
    s._targets = {case.case_id: eval_targets(case, True, "CYCLE")}
    replay_case, _ = case_for(explainer, alert=14)
    replay_case.case_id = "test_T1"
    s._replay = {"test_T1": replay_case}
    return s, case


def test_dev_cases_carry_labels_and_rules(explainer, tmp_path):
    s, case = service_with(explainer, tmp_path)
    rows = s.list_cases("dev")
    assert rows[0]["case_id"] == case.case_id and rows[0]["is_laundering"] is True and rows[0]["rules"] == "SUPPORTED"
    detail = s.case_detail(case.case_id)
    assert detail["label"]["target_verdict"] == "SUPPORTED" and "rules" in detail["reports"]
    assert detail["case"]["evidence"] and "provenance" not in detail["case"]


def test_replay_cases_never_show_labels(explainer, tmp_path):
    s, _ = service_with(explainer, tmp_path)
    row = s.list_cases("replay")[0]
    assert not {"is_laundering", "pattern", "target_verdict"} & set(row)
    detail = s.case_detail("test_T1")
    assert "label" not in detail and detail["source"] == "replay"


def test_investigate_rules_and_llm_off(explainer, tmp_path):
    s, case = service_with(explainer, tmp_path)
    out = s.investigate(case.case_id, "rules")
    assert out["report"]["verification"]["final_verdict"] == "SUPPORTED"
    with pytest.raises(RuntimeError, match="endpoint is off"):
        s.investigate(case.case_id, "llm")
    with pytest.raises(KeyError):
        s.investigate("nope")
    assert s.status()["llm_enabled"] is False


def test_alert_key_matches_case_and_replay_formats():
    assert _alert_key("2022-09-15 01:25:00", "A", "B", 19807.594) == _alert_key("2022-09-15T01:25:00", "A", "B", 19807.59)
