import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

xgb = pytest.importorskip("xgboost")

from src.aml.v3.case_builder import BuilderConfig, CaseBuilder, audit_case  # noqa: E402
from src.aml.v3.history import PointInTimeStore, to_minute  # noqa: E402
from src.aml.v3.labels import LabelSource, parse_pattern_file  # noqa: E402
from src.aml.v3.schemas import CaseV3  # noqa: E402
from src.aml.v3.why_flagged import WhyFlaggedExplainer  # noqa: E402

LIVE = Path(__file__).resolve().parents[1] / "data" / "live"
FEATURES = json.loads((LIVE / "live_model.json").read_text())["features"]

# (time, from_bank, src, to_bank, dst, amount, format, label)
ROWS = [
    ("2022-09-01 00:05", 1, "A", 2, "B", 100.0, "ACH", 0),      # 0  A->B long before
    ("2022-09-08 12:00", 3, "C", 2, "B", 250.0, "Wire", 0),     # 1  C->B 7d+ before alert
    ("2022-09-09 11:00", 3, "C", 1, "A", 300.0, "ACH", 1),      # 2  C->A within 7d
    ("2022-09-10 09:30", 1, "A", 1, "A", 50.0, "ACH", 0),       # 3  A self-transfer within 24h
    ("2022-09-10 09:59", 2, "B", 3, "D", 75.0, "Cash", 0),      # 4  B->D one minute before
    ("2022-09-10 10:00", 1, "A", 2, "B", 9000.0, "ACH", 1),     # 5  ALERT
    ("2022-09-10 10:00", 3, "C", 2, "B", 400.0, "ACH", 1),      # 6  same minute: excluded
    ("2022-09-10 10:01", 1, "A", 3, "D", 500.0, "ACH", 1),      # 7  after: excluded
    ("2022-09-12 08:00", 2, "B", 1, "A", 600.0, "ACH", 0),      # 8  after: excluded
]
ALERT = 5


def frame(rows=ROWS):
    df = pd.DataFrame(rows, columns=["Timestamp", "From Bank", "src_acct", "To Bank", "dst_acct",
                                     "Amount Paid", "Payment Format", "Is Laundering"])
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df["Amount Received"] = df["Amount Paid"]
    df["Payment Currency"] = "US Dollar"
    df["Receiving Currency"] = "US Dollar"
    return df


def store(rows=ROWS):
    df = frame(rows)
    return PointInTimeStore(df, {"test": len(df)}, {"splits": {"test": {"sha256": "sha256:fake"}}})


@pytest.fixture(scope="module")
def explainer():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, len(FEATURES))).astype(np.float32)
    y = (X[:, 1] > 0.3).astype(int)
    booster = xgb.train({"objective": "binary:logistic", "max_depth": 2, "seed": 0},
                        xgb.DMatrix(X, label=y, feature_names=FEATURES), num_boost_round=10)
    return WhyFlaggedExplainer(booster, FEATURES, threshold=0.5)


def alert_features():
    x = np.zeros(len(FEATURES), np.float32)
    x[1] = 2.0  # is_ACH high -> positive contribution
    return x


def build(explainer, s=None, **cfg):
    s = s or store()
    return CaseBuilder(s, explainer, "## FAN_IN ...", BuilderConfig(**cfg)).build("test", ALERT, alert_features())


def ev(case, kind):
    return next(e for e in case.evidence if e.kind == kind)


def test_queries_are_strictly_before_the_alert_minute():
    s = store()
    before = to_minute("2022-09-10 10:00")
    b = s.account_code("B")
    assert list(s.received_before(b, before)) == [0, 1]           # rows 5, 6 share the alert minute
    assert list(s.sent_before(b, before)) == [4]
    assert list(s.sent_before(s.account_code("A"), before)) == [0, 3]
    assert list(s.received_before(b, before, since=before - 7 * 1440)) == [1]   # Sep 8 12:00 is inside 7 days
    assert list(s.received_before(b, before, since=before - 1440)) == []


def test_case_is_valid_and_has_only_past_history(explainer):
    case = build(explainer)
    assert case.validate() == []
    assert case.as_of == "2022-09-10T10:00:00"
    assert case.alert["tx_id"] == "T5" and "Is Laundering" not in json.dumps(case.model_input())
    sender, receiver = ev(case, "sender_history"), ev(case, "receiver_history")
    assert set(sender.tx_ids) == {"T0", "T2", "T3"} and set(receiver.tx_ids) == {"T0", "T1", "T4"}
    assert sender.as_of == "2022-09-10T09:30:00" and receiver.as_of == "2022-09-10T09:59:00"
    report = audit_case(case, store())
    assert report["errors"] == [] and report["future_rows"] == 0 and report["cited"] == 7
    assert [t["direction"] for t in sender.data["recent_transactions"]] == ["self", "received", "sent"]


def test_window_counts_and_self_transfers(explainer):
    sender = ev(build(explainer), "sender_history").data
    assert sender["sent"]["total"] == 2 and sender["sent"]["last_24h"] == 1 and sender["sent"]["last_7d"] == 1
    assert sender["sent"]["self_transfers"] == 1 and sender["sent"]["distinct_recipients"] == 1
    assert sender["received"]["total"] == 2 and sender["received"]["distinct_senders"] == 1  # C, plus A itself
    assert sender["first_seen"] == "2022-09-01T00:05:00"
    receiver = ev(build(explainer), "receiver_history").data
    assert receiver["received"]["last_7d"] == 1 and receiver["received"]["last_24h"] == 0
    assert receiver["received"]["total"] == 2
    assert [t["tx_id"] for t in receiver["recent_transactions"]] == ["T4", "T1", "T0"]


def test_recent_list_is_capped(explainer):
    sender = ev(build(explainer, recent_n=2), "sender_history")
    assert sender.data["recent_shown"] == 2 and sender.data["recent_total"] == 3  # self-transfer counted once
    assert sender.tx_ids == ["T3", "T2"]


def test_future_and_same_minute_rows_do_not_change_the_case(explainer):
    base = build(explainer).model_input()
    more = ROWS[:7] + [("2022-09-10 10:00", 1, "A", 3, "D", 1.0, "ACH", 1)] + ROWS[7:] + \
        [("2022-09-15 00:00", 3, "C", 1, "A", 99999.0, "Wire", 1), ("2022-09-16 00:00", 1, "A", 2, "B", 5.0, "ACH", 0)]
    assert build(explainer, store(more)).model_input() == base


def test_labels_do_not_change_the_case(explainer):
    flipped = [r[:-1] + (1 - r[-1],) for r in ROWS]
    assert build(explainer, store(flipped)).to_dict() == build(explainer).to_dict()


def test_audit_catches_injected_leaks(explainer):
    s = store()
    case = build(explainer, s)

    leaked = copy.deepcopy(case)
    ev(leaked, "sender_history").tx_ids.append("T7")
    ev(leaked, "sender_history").data["recent_transactions"].append({"tx_id": "T7", "time": "2022-09-10T10:01:00"})
    r = audit_case(leaked, s)
    assert r["future_rows"] == 1 and any("after the alert" in e for e in r["errors"])

    labelled = copy.deepcopy(case)
    ev(labelled, "receiver_history").data["community_fraud_rate"] = 0.3
    ev(labelled, "receiver_history").data["src_out_degree"] = 41
    r = audit_case(labelled, s)
    assert r["label_fields"] == 1 and r["full_graph_fields"] >= 1

    self_in_history = copy.deepcopy(case)
    ev(self_in_history, "receiver_history").tx_ids.append("T5")
    ev(self_in_history, "receiver_history").data["recent_transactions"].append({"tx_id": "T5"})
    assert any("alert transaction itself" in e for e in audit_case(self_in_history, s)["errors"])

    unknown = copy.deepcopy(case)
    ev(unknown, "alert_transaction").tx_ids.append("T999")
    assert any("unresolved" in e for e in audit_case(unknown, s)["errors"])


def test_case_round_trips_through_json(explainer):
    case = build(explainer)
    assert CaseV3.from_dict(json.loads(json.dumps(case.to_dict()))) == case
    assert case.budget.used_tokens > 0 and all(e.tokens > 0 for e in case.evidence)
    assert case.provenance["data_hashes"] == {"test": "sha256:fake"}


PATTERN_TEXT = """BEGIN LAUNDERING ATTEMPT - FAN-IN:  Max 3-degree Fan-In
2022/09/09 11:00,003,C,001,A,300.00,US Dollar,300.00,US Dollar,ACH,1
2022/09/10 10:00,001,A,002,B,9000.00,US Dollar,9000.00,US Dollar,ACH,1
END LAUNDERING ATTEMPT - FAN-IN

BEGIN LAUNDERING ATTEMPT - STACK
2022/09/20 10:00,001,A,002,B,1.00,US Dollar,1.00,US Dollar,ACH,1
END LAUNDERING ATTEMPT - STACK
"""


def test_labels_match_attempts_and_keep_undocumented_rows(tmp_path):
    path = tmp_path / "patterns.txt"
    path.write_text(PATTERN_TEXT)
    pat = parse_pattern_file(path)
    assert list(pat["pattern"].unique()) == ["FAN_IN", "STACK"]
    s = store()
    src = LabelSource(s, path)
    alert = src.labels("test_T5", ALERT)
    assert alert.is_laundering and alert.pattern == "FAN_IN" and alert.attempt_id == "0"
    assert alert.validate() == []
    undocumented = src.labels("test_T7", 7)                       # laundering, not in the file
    assert undocumented.is_laundering and undocumented.pattern is None
    legit = src.labels("test_T4", 4)
    assert not legit.is_laundering and legit.pattern is None
    assert src.match_report["matched_rows"] == 2 and src.match_report["undocumented_rows"] == 2
