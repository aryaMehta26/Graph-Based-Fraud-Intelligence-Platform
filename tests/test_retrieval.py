"""Unit tests for #41: one scenario with every typology signal, checked by hand.

Alert: A -> B, 9,000 USD by ACH at 2022-09-10 10:00. Window: 7 days before that.

    S -> X1, S -> X2, X1 -> B, X2 -> B     scatter-gather into B (origin S via 2 intermediaries)
    B -> C, C -> A                         3-cycle closed by the alert
    B -> A                                 2-cycle closed by the alert, receiver paid sender
    A -> Y, A -> Y2, Y -> Z, Y2 -> Z       sender's money reconverges at Z
    Y -> B                                 sender's money already reached the receiver via Y
    D -> A one hour before                 pass-through
    A -> B on Sep 1 (9,000) and Sep 8      established pair, one same-amount repeat
    same-minute C -> A and later B -> A    must never appear
"""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

xgb = pytest.importorskip("xgboost")

from src.aml.v3.case_builder import BuilderConfig, CaseBuilder, audit_case  # noqa: E402
from src.aml.v3.history import PointInTimeStore  # noqa: E402
from src.aml.v3.retrieval import RetrievalConfig, Retriever, check_evidence_times, enforce_budget  # noqa: E402
from src.aml.v3.schemas import EVIDENCE_KINDS  # noqa: E402
from src.aml.v3.why_flagged import WhyFlaggedExplainer  # noqa: E402

LIVE = Path(__file__).resolve().parents[1] / "data" / "live"
FEATURES = json.loads((LIVE / "live_model.json").read_text())["features"]

ROWS = [  # time, src, dst, amount, label
    ("2022-09-01 00:05", "A", "B", 9000.00, 0),
    ("2022-09-08 10:00", "A", "B", 100.00, 0),
    ("2022-09-09 08:00", "S", "X1", 4000.00, 1),
    ("2022-09-09 08:05", "S", "X2", 4100.00, 1),
    ("2022-09-09 09:00", "X1", "B", 3900.00, 1),
    ("2022-09-09 09:10", "X2", "B", 4000.00, 1),
    ("2022-09-09 12:00", "B", "C", 700.00, 0),
    ("2022-09-09 13:00", "C", "A", 650.00, 0),
    ("2022-09-09 14:00", "B", "A", 300.00, 0),
    ("2022-09-09 15:00", "A", "Y", 1200.00, 0),
    ("2022-09-09 15:30", "A", "Y2", 1300.00, 0),
    ("2022-09-09 16:00", "Y", "Z", 1100.00, 0),
    ("2022-09-09 17:00", "Y2", "Z", 1250.00, 0),
    ("2022-09-09 18:00", "Y", "B", 50.00, 0),
    ("2022-09-10 09:00", "D", "A", 5000.00, 0),
    ("2022-09-10 09:30", "E", "F", 100.00, 0),
    ("2022-09-10 09:40", "E", "F", 20000.00, 0),
    ("2022-09-10 10:00", "A", "B", 9000.00, 1),   # ALERT (row 17)
    ("2022-09-10 10:00", "C", "A", 999.00, 1),    # same minute: never visible
    ("2022-09-10 11:00", "B", "A", 888.00, 1),    # later: never visible
]
ALERT = 17


def store(rows=ROWS):
    df = pd.DataFrame(rows, columns=["Timestamp", "src_acct", "dst_acct", "Amount Paid", "Is Laundering"])
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df["From Bank"], df["To Bank"] = 1, 2
    df["Amount Received"] = df["Amount Paid"]
    df["Payment Currency"] = df["Receiving Currency"] = "US Dollar"
    df["Payment Format"] = "ACH"
    return PointInTimeStore(df, {"test": len(df)}, {"splits": {"test": {"sha256": "sha256:fake"}}})


@pytest.fixture(scope="module")
def explainer():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, len(FEATURES))).astype(np.float32)
    booster = xgb.train({"objective": "binary:logistic", "max_depth": 2, "seed": 0},
                        xgb.DMatrix(X, label=(X[:, 1] > 0.3).astype(int), feature_names=FEATURES), 10)
    return WhyFlaggedExplainer(booster, FEATURES, threshold=0.5)


def case_for(explainer, s=None, max_tokens=20000, rows=None, alert=ALERT, **cfg):
    s = s or store(rows or ROWS)
    x = np.zeros(len(FEATURES), np.float32)
    x[1] = 2.0
    case = CaseBuilder(s, explainer, "", BuilderConfig()).build("test", alert, x)
    return Retriever(s, RetrievalConfig(max_tokens=max_tokens, **cfg)).apply(case), s


def ev(case, ev_id):
    return next(e for e in case.evidence if e.id == ev_id).data


def test_all_eleven_kinds_with_ids_and_a_clean_audit(explainer):
    case, s = case_for(explainer)
    assert [e.kind for e in case.evidence] == list(EVIDENCE_KINDS)
    assert len({e.id for e in case.evidence}) == 11
    assert case.validate() == [] and check_evidence_times(case) == []
    report = audit_case(case, s)
    assert report["errors"] == [] and report["future_rows"] == 0
    assert case.budget.dropped_ids == [] and case.budget.used_tokens > 0


def test_repeated_pair(explainer):
    d = ev(case_for(explainer)[0], "ev_pair")
    assert d["sender_to_receiver"]["count"] == 2 and d["sender_to_receiver"]["same_amount_as_alert"] == 1
    assert d["sender_to_receiver"]["first_time"] == "2022-09-01T00:05:00"
    assert d["receiver_to_sender"]["count"] == 1 and d["relationship"] == "established"


def test_counterparty_counts(explainer):
    d = ev(case_for(explainer)[0], "ev_counterparties")
    assert (d["sender_paid"]["distinct_24h"], d["sender_paid"]["distinct_7d"], d["sender_paid"]["distinct_all"]) == (2, 3, 3)
    assert (d["receiver_paid_by"]["distinct_24h"], d["receiver_paid_by"]["distinct_7d"], d["receiver_paid_by"]["distinct_all"]) == (1, 4, 4)
    assert d["sender_paid"]["top"][0]["account"] == "B" and d["sender_paid"]["top"][0]["payments"] == 2


def test_flow_into_receiver_finds_the_scatter_gather(explainer):
    d = ev(case_for(explainer)[0], "ev_flow_in")
    assert d["paths"] == 3 and d["origins"] == 2 and d["intermediaries"] == 3 and d["sender_is_origin"]
    assert d["converging_origins"] == [{"origin": "S", "via": 2, "intermediaries": ["X1", "X2"]}]


def test_flow_out_of_sender_finds_reconvergence(explainer):
    d = ev(case_for(explainer)[0], "ev_flow_out")
    assert d["paths"] == 4 and d["end_points"] == 3 and d["first_hop_recipients"] == 3
    assert d["paths_reaching_receiver"] == 1
    assert d["converging_end_points"][0]["end"] == "Z" and d["converging_end_points"][0]["via"] == 2
    assert [h["to"] for h in d["examples"][0]["hops"]] == ["Y", "B"]  # path to the receiver listed first


def test_cycles_closed_by_the_alert(explainer):
    d = ev(case_for(explainer)[0], "ev_cycle")
    assert d["closes_cycle"] and d["cycles_by_length"] == {"2": 1, "3": 1}


def test_pass_through(explainer):
    d = ev(case_for(explainer)[0], "ev_pass_through")
    assert d["received_24h"] == 3 and d["minutes_since_last_received"] == 60
    assert d["last_received"]["from"] == "D" and d["alert_vs_last_received"] == 1.8
    assert d["inflow_24h_by_currency"] == {"US Dollar": 5950.0}


def test_new_counterparty(explainer):
    d = ev(case_for(explainer)[0], "ev_new_counterparty")
    assert d["first_payment_sender_to_receiver"] is False
    assert (d["sender_new_recipients_7d"], d["sender_recipients_all"]) == (2, 3)
    assert d["sender_first_seen"] == "2022-09-01T00:05:00" and d["sender_age_days"] == pytest.approx(9.41, abs=0.01)


def test_peer_comparison(explainer):
    d = ev(case_for(explainer)[0], "ev_peer")
    assert d["market_peers"] == 3                         # D->A 09:00, E->F 09:30, 09:40; not the alert minute
    assert d["alert_percentile_in_market"] == pytest.approx(66.7)
    assert d["sender_same_currency_payments"] == 4 and d["alert_vs_sender_median"] == pytest.approx(9000 / 1250)
    assert d["sender_mean_amount"] == pytest.approx(2900.0)
    assert d["sender_median_amount"] == pytest.approx(1250.0)
    assert d["receiver_same_currency_received"] == 5
    assert d["receiver_mean_amount"] == pytest.approx(3410.0)


def test_future_rows_and_labels_change_nothing(explainer):
    base = case_for(explainer)[0].model_input()
    later = ROWS + [("2022-09-11 00:00", "B", "C", 5.0, 1), ("2022-09-12 00:00", "C", "A", 5.0, 1)]
    flipped = [r[:-1] + (1 - r[-1],) for r in ROWS]
    assert case_for(explainer, store(later))[0].model_input() == base
    assert case_for(explainer, store(flipped))[0].model_input() == base


def test_window_limits_paths(explainer):
    short = case_for(explainer, window=30 * 60)[0]        # 30 hours: Sep 8 payment drops out of paths
    assert ev(short, "ev_flow_out")["paths"] == 3
    assert ev(short, "ev_new_counterparty")["sender_new_recipients_7d"] == 2


def test_budget_drops_lowest_priority_first_and_keeps_the_core(explainer):
    full, _ = case_for(explainer)
    limit = full.budget.used_tokens - 1
    tight, _ = case_for(explainer, max_tokens=limit)
    assert tight.budget.dropped_ids[0] == "ev_peer" and tight.budget.used_tokens <= limit
    tiny, _ = case_for(explainer, max_tokens=10)
    assert [e.id for e in tiny.evidence] == ["ev_alert", "ev_sender_history", "ev_receiver_history"]
    assert len(tiny.budget.dropped_ids) == 8


def test_audit_catches_a_listed_id_missing_from_tx_ids(explainer):
    case, s = case_for(explainer)
    broken = copy.deepcopy(case)
    next(e for e in broken.evidence if e.id == "ev_cycle").tx_ids.pop()
    assert any("tx_ids differ" in e for e in audit_case(broken, s)["errors"])


def test_enforce_budget_is_idempotent(explainer):
    case, _ = case_for(explainer, max_tokens=2000)
    before = [e.id for e in case.evidence]
    enforce_budget(case, 2000, Retriever(store()).count_tokens)
    assert [e.id for e in case.evidence] == before
