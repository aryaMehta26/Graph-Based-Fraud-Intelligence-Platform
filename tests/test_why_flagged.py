import json
import math
from pathlib import Path

import numpy as np
import pytest

xgb = pytest.importorskip("xgboost")

from src.aml.v3.schemas import Budget, CaseV3, EvidenceItem, Knowledge  # noqa: E402
from src.aml.v3.why_flagged import DESCRIPTIONS, WhyFlaggedExplainer, describe  # noqa: E402

LIVE = Path(__file__).resolve().parents[1] / "data" / "live"
FEATURES = json.loads((LIVE / "live_model.json").read_text())["features"]


def tiny_explainer(threshold=0.5):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, len(FEATURES))).astype(np.float32)
    y = (X[:, 1] + 0.5 * X[:, 29] > 0.8).astype(int)  # is_ACH and pair_prior_cnt drive the label
    booster = xgb.train({"objective": "binary:logistic", "max_depth": 3, "seed": 0},
                        xgb.DMatrix(X, label=y, feature_names=FEATURES), num_boost_round=20)
    return WhyFlaggedExplainer(booster, FEATURES, threshold), X


def test_every_deployed_feature_has_a_description():
    assert set(FEATURES) <= set(DESCRIPTIONS)
    for f in FEATURES:
        for value in (0.0, 1.0, 7.0, float("nan")):
            text = describe(f, value)
            assert text and f not in text or text.endswith("is missing")


def test_descriptions_read_correctly():
    assert describe("is_ACH", 1.0) == "paid by ACH"
    assert describe("pair_prior_cnt", 0) == "first payment from the sender to this receiver"
    assert describe("pair_prior_cnt", 3) == "sender paid this receiver 3 times before"
    assert describe("src_out_cnt_1h", 1) == "sender made 1 other payment in the previous hour"
    assert describe("src_out_gap", float("nan")) == "this is the sender's first payment in the data"
    assert describe("src_out_gap", 90) == "1.5 hours since the sender last paid anyone"
    assert describe("src_out_amt_dev_7d", math.log(6.2)) == \
        "amount is 6.2x the sender's typical outgoing payment over the previous 7 days"
    assert describe("amount_bucket", 3) == "amount band 1K-5K"
    assert describe("dow", 3) == "sent on a Thursday"
    assert describe("log_amount", math.log1p(12500)) == "payment of about 12,500"


def test_unknown_feature_is_refused():
    booster = tiny_explainer()[0].booster
    with pytest.raises(ValueError):
        WhyFlaggedExplainer(booster, FEATURES[:-1] + ["made_up_feature"], 0.5)


def test_contributions_add_up_to_the_margin():
    explainer, X = tiny_explainer()
    contribs, bias, margin = explainer.contributions(X[:50])
    assert np.allclose(contribs.sum(1) + bias, margin, atol=1e-4)


def test_top_reasons_are_positive_sorted_and_described():
    explainer, X = tiny_explainer()
    for exp in explainer.explain(X[:50], top_k=3):
        shaps = [c.shap for c in exp.contributions]
        assert len(shaps) <= 3 and all(s > 0 for s in shaps) and shaps == sorted(shaps, reverse=True)
        assert all(c.validate() == [] for c in exp.contributions)
        assert exp.detector.validate() == []
        assert exp.detector.decision == ("SUSPICIOUS" if exp.detector.score >= 0.5 else "LEGITIMATE")
        assert math.isclose(exp.detector.score, 1 / (1 + math.exp(-exp.margin)), rel_tol=1e-6)


def test_deployed_model_explains_a_replay_alert_and_fills_a_valid_case():
    pd = pytest.importorskip("pandas")
    explainer = WhyFlaggedExplainer.from_live_bundle(LIVE)
    replay = pd.read_parquet(LIVE / "replay_v2_leakfree.parquet").head(2000)
    X = replay[explainer.features].to_numpy(np.float32)
    exps = explainer.explain(X)
    alerts = [i for i, e in enumerate(exps) if e.detector.decision == "SUSPICIOUS"]
    assert alerts, "the first replay rows contain alerts"
    exp, row = exps[alerts[0]], replay.iloc[alerts[0]]
    assert exp.contributions and exp.detector.calibrated_probability is not None

    as_of = str(row["Timestamp"]).replace(" ", "T")
    case = CaseV3(
        case_id="replay_alert", split="live", as_of=as_of,
        alert={"tx_id": f"replay_{alerts[0]}", "from": row["src_acct"], "to": row["dst_acct"], "amount": float(row["Amount Paid"])},
        detector=exp.detector, detector_explanation=exp.contributions,
        evidence=[EvidenceItem("ev_alert", "alert_transaction", {"amount": float(row["Amount Paid"])}, as_of)],
        knowledge=Knowledge("aml-typologies-v1", ""), budget=Budget(max_tokens=6000),
    )
    assert case.validate() == []
