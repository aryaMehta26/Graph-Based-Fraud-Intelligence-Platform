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


class FakeLlm:
    """Stands in for the Modal-served model."""
    def __init__(self, generate):
        from src.aml.v3.evaluation import ModelInvestigator
        self.investigate = ModelInvestigator("llm", generate).investigate


def test_live_report_becomes_the_main_report_of_a_replay_case(explainer, tmp_path):
    from src.aml.v3.evaluation import rules_json_stub
    s, case = service_with(explainer, tmp_path)
    s.llm_backend_spec, s._llm = "openai:x,model=aml", FakeLlm(rules_json_stub())
    assert s.case_detail("test_T1")["primary"] == "rules"
    s.investigate("test_T1", "llm")
    detail = s.case_detail("test_T1")
    assert detail["primary"] == "llama-live" and "label" not in detail
    assert s.queue("replay")[0]["verdict_by"] == "llama-live"
    s.investigate(case.case_id, "llm")  # dev cases keep their evaluated reports
    assert "llama-live" not in s.case_detail(case.case_id)["reports"]


def test_failed_live_report_is_an_error_and_is_not_kept(explainer, tmp_path):
    def down(case, feedback=None):
        raise OSError("connection refused")
    s, _ = service_with(explainer, tmp_path)
    s.llm_backend_spec, s._llm = "openai:x,model=aml", FakeLlm(down)
    with pytest.raises(RuntimeError, match="connection refused"):
        s.investigate("test_T1", "llm")
    assert s.live_reports() == {} and s.case_detail("test_T1")["primary"] == "rules"


def test_stand_out_is_kept_checked_and_never_loses_the_report(explainer, tmp_path, monkeypatch):
    import json
    from src.aml.v3.evaluation import rules_json_stub
    s, _ = service_with(explainer, tmp_path)
    s.llm_backend_spec, s._llm = "openai:x,model=aml", FakeLlm(rules_json_stub())
    monkeypatch.setenv("V3_CHAT_BACKEND", "openai:x,model=base")
    row = s.case_detail("test_T1")["view"]["normal_vs_now"][0]
    s._writer = lambda msgs, schema: json.dumps({"points": [{"check": row["check"], "finding": "987,654.00 Euro", "context": ""}] * 2})
    s.investigate("test_T1", "llm")
    out = s.case_detail("test_T1")["reports"]["llama-live"]["stands_out"]
    assert len(out["points"]) == 1 and out["points"][0]["evidence_id"] == row["evidence_id"]
    assert any("not in that check" in p for p in out["problems"])

    def down(msgs, schema):
        raise OSError("timed out")
    s._writer = down
    s.investigate("test_T1", "llm")
    kept = s.case_detail("test_T1")
    assert kept["primary"] == "llama-live" and "timed out" in kept["reports"]["llama-live"]["stands_out"]["error"]


def test_live_demo_set_is_blind_and_separate_from_the_dev_case(explainer, tmp_path, monkeypatch):
    import src.aml.v3.service as service
    from src.aml.v3.evaluation import rules_json_stub
    monkeypatch.setattr(service, "LIVE_MIN_UNUSUAL", 0)
    monkeypatch.delenv("V3_CHAT_BACKEND", raising=False)
    s, case = service_with(explainer, tmp_path)
    s.llm_backend_spec, s._llm = "openai:x,model=aml", FakeLlm(rules_json_stub())
    live_id = "live_" + case.case_id
    assert not {"is_laundering", "target_verdict"} & set(s.queue("live")[0])
    detail = s.case_detail(live_id)
    assert detail["source"] == "live" and detail["primary"] == "rules" and "label" not in detail
    s.investigate(live_id, "llm")
    assert s.case_detail(live_id)["primary"] == "llama-live" and s.case_detail(case.case_id)["primary"] == "rules"


def test_incomplete_account_history_is_not_read_as_no_money_received(explainer, tmp_path):
    s, case = service_with(explainer, tmp_path)
    sender = next(e for e in case.evidence if e.id == "ev_sender_history")
    sender.data["received"] = {"total": 5, "self_transfers": 1, "currencies": {case.alert["payment_currency"]: 5}}

    class Store:
        count = 0
        def available(self): return True
        def inflows(self, *_): return {"total": 0.0, "count": self.count, "largest": []}
    s.accounts = Store()
    assert s._inflows(case) is None
    s.accounts.count = 4
    assert s._inflows(case)["count"] == 4


def test_accounts_tab_falls_back_to_the_case_evidence(explainer, tmp_path):
    s, case = service_with(explainer, tmp_path)  # no history file at all
    a = s.account(case.case_id, str(case.alert["from_account"]))
    assert a["found"] and a["partial"] and a["history_source"] == "case evidence"
    assert all(t["time"] < case.as_of for t in a["recent"])
    assert not s.account(case.case_id, "FFFFFFFFF")["found"]


def test_an_overview_alert_outside_the_live_set_opens_blind(explainer, tmp_path, monkeypatch):
    import src.aml.v3.service as service
    monkeypatch.setattr(service, "LIVE_MIN_UNUSUAL", 99)
    s, _ = service_with(explainer, tmp_path)
    assert s.queue("live") == []
    d = s.case_detail("live_test_T1")
    assert d["source"] == "live" and d["case_id"] == "live_test_T1" and "label" not in d


def test_ask_writes_every_fact_and_replaces_sentences_that_fail(explainer, tmp_path):
    import json
    from src.aml.v3.chat import ask, facts_for
    s, case = service_with(explainer, tmp_path)
    checks = s.case_detail(case.case_id)["view"]["normal_vs_now"]
    q = f"Why did the detector flag {case.alert['from_account']}'s payment?"
    lead, facts = facts_for(case, None, checks, q)
    unusual = [c for c in checks if c["status"] == "unusual"]
    assert "report says" not in lead.text and len([f for f in facts if f.kind == "unusual"]) == len(unusual) > 0
    good = ask(lambda m, schema: json.dumps({"answer": lead.text, **{f"F{i + 1}": f.text for i, f in enumerate(facts)}}), case, None, checks, q)
    assert good["replaced"] == 0 and good["attempts"] == 1 and not good["checks"]["ungrounded_numbers"]
    shown = facts[:4]
    assert good["answer"].count("\n- ") == len(shown) and all(f"[{f.ids[0]}]" in good["answer"] for f in shown)
    bad = ask(lambda m, schema: json.dumps({f"F{i + 1}": "It paid 987,654.32 Euro to FFFFFFFFF." for i in range(len(facts))}), case, None, checks, q)
    assert bad["replaced"] == len(facts[:4]) + 1 and bad["attempts"] == 2 and "987,654.32" not in bad["answer"]


def test_questions_about_two_accounts_use_every_payment_between_them(explainer, tmp_path):
    import pandas as pd
    from src.aml.v3.accounts import AccountStore
    from src.aml.v3.chat import _topic, pair_accounts
    s, case = service_with(explainer, tmp_path)
    a, b = "80AAAA111", "80BBBB222"
    before, after = pd.Timestamp(case.as_of) - pd.Timedelta(days=9), pd.Timestamp(case.as_of) + pd.Timedelta(hours=1)
    pd.DataFrame([{"Timestamp": t, "src_acct": x, "dst_acct": y, "Amount Paid": n, "Payment Currency": "Euro", "Payment Format": "ACH"}
                  for t, x, y, n in ((before, a, b, 10.0), (before + pd.Timedelta(days=8), a, b, 20.0), (before, b, a, 5.0), (after, a, b, 99.0))]).to_parquet(tmp_path / "h.parquet")
    s.accounts = AccountStore(tmp_path / "h.parquet")
    q = f"How many past transactions were there between {a} and {b}?"
    assert _topic(q) == "pair" and pair_accounts(q) == [a, b]
    lead, out, back = s._pair_history(case, [a, b])
    assert "3 payments" in lead.text and "2 times, 30.00 Euro in total; 1 of them" in out.text and "once: 5.00 Euro" in back.text
    assert _topic("Which connected account should I inspect first, and why?") == "first"
    assert _topic(f"Why did the detector flag {a}'s payment?") == "why"
