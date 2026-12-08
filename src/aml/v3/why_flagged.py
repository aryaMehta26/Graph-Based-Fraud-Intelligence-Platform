"""Why flagged: per-alert M4 feature contributions in plain language (#42).

The detector explanation in every case and report comes from here, never from the LLM.
Contributions are XGBoost ``pred_contribs`` (exact TreeSHAP for the deployed booster), so for
every row ``bias + sum(contributions) == margin`` and ``sigmoid(margin) == score``.

Feature definitions follow experiments/pattern_features/build_pattern_features.py and
build_extra_features.py: every feature of a payment at minute t uses only earlier minutes,
history starts at the beginning of the clean split (Sep 1), gaps and ages are in minutes and
``*_amt_dev_7d`` is log(amount) minus the mean log amount of the window.

Usage (prints a real alert from the bundled replay window):
    python -m src.aml.v3.why_flagged
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .schemas import Detector, ShapContribution, WhyFlagged

ROOT = Path(__file__).resolve().parents[3]
LIVE = ROOT / "data" / "live"
MODEL_NAME = "m4_v2_leakfree"

AMOUNT_BANDS = ["<100", "100-500", "500-1K", "1K-5K", "5K-10K", "10K-50K", "50K-100K", "100K-1M", "1M-1B", ">1B"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
FORMATS = {"is_ACH": "ACH", "is_Cheque": "cheque", "is_CC": "credit card", "is_Wire": "wire", "is_Bitcoin": "Bitcoin"}
WINDOWS = {"1h": "hour", "1d": "24 hours", "7d": "7 days"}


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _n(value: Any) -> int:
    return int(round(float(value)))


def _times(count: Any, one: str, many: Optional[str] = None) -> str:
    k = _n(count)
    return f"{k:,} {one if k == 1 else (many or one + 's')}"


def _duration(minutes: Any) -> str:
    m = float(minutes)
    if m < 60:
        return _times(m, "minute")
    if m < 48 * 60:
        return f"{m / 60:.1f} hours"
    return f"{m / 1440:.1f} days"


def _ratio(log_diff: float) -> str:
    r = math.exp(log_diff)
    return f"{r:.1f}x" if r >= 1 else f"{r:.2f}x"


def _flag(yes: str, no: str) -> Callable[[Any], str]:
    return lambda v: yes if float(v) >= 0.5 else no


def _count(template: str, one: str, many: Optional[str] = None, zero: Optional[str] = None) -> Callable[[Any], str]:
    def text(v: Any) -> str:
        if zero is not None and _n(v) == 0:
            return zero
        return template.format(n=_times(v, one, many))
    return text


def _gap(who: str, event: str, first: str) -> Callable[[Any], str]:
    return lambda v: first if _missing(v) else f"{_duration(v)} since {who} last {event}"


def _age(who: str) -> Callable[[Any], str]:
    return lambda v: (f"{who} first appears in the data at this minute" if _missing(v)
                      else f"{who} first appeared in the data {_duration(v)} earlier")


def _dev(who: str, direction: str) -> Callable[[Any], str]:
    return lambda v: (f"{who} has no {direction} payments in the previous 7 days to compare with" if _missing(v)
                      else f"amount is {_ratio(float(v))} the {who}'s typical {direction} payment over the previous 7 days")


def _amount(v: Any) -> str:
    return f"payment of about {math.expm1(float(v)):,.0f}"


def _band(v: Any) -> str:
    k = _n(v)
    return f"amount band {AMOUNT_BANDS[k]}" if 0 <= k < len(AMOUNT_BANDS) else f"amount band code {k}"


def _logratio(v: Any) -> str:
    if _missing(v):
        return "amount paid or received is missing"
    if abs(float(v)) < 1e-6:
        return "amount paid equals amount received"
    return f"amount paid is {_ratio(float(v))} the amount received (log1p ratio {float(v):.2f})"


DESCRIPTIONS: dict[str, Callable[[Any], str]] = {
    "log_amount": _amount,
    **{name: _flag(f"paid by {fmt}", f"not paid by {fmt}") for name, fmt in FORMATS.items()},
    "hour": lambda v: f"sent at {_n(v):02d}:00",
    "dow": lambda v: f"sent on a {DAYS[_n(v) % 7]}",
    "is_weekend": _flag("sent on a weekend", "sent on a weekday"),
    "is_cross_currency": _flag("paid and received in different currencies", "paid and received in the same currency"),
    "amount_bucket": _band,
    **{f"src_out_cnt_{w}": _count("sender made {n} in the previous " + span, "other payment")
       for w, span in WINDOWS.items()},
    **{f"dst_in_cnt_{w}": _count("receiver got {n} in the previous " + span, "other payment")
       for w, span in WINDOWS.items()},
    "src_out_amt_dev_7d": _dev("sender", "outgoing"),
    "src_out_total": _count("sender made {n} before this one", "payment"),
    "src_out_gap": _gap("the sender", "paid anyone", "this is the sender's first payment in the data"),
    "dst_in_total": _count("receiver got {n} before this one", "payment"),
    "dst_in_gap": _gap("the receiver", "received money", "this is the first payment the receiver gets in the data"),
    "src_in_cnt_1d": _count("sender received {n} in the previous 24 hours", "payment"),
    "src_in_cnt_7d": _count("sender received {n} in the previous 7 days", "payment"),
    "src_in_amt_dev_7d": _dev("sender", "incoming"),
    "src_in_total": _count("sender received {n} before this one", "payment"),
    "src_in_gap": _gap("the sender", "received money", "sender has not received any money in the data"),
    "dst_out_cnt_1d": _count("receiver made {n} in the previous 24 hours", "payment"),
    "dst_out_total": _count("receiver made {n} before this one", "payment"),
    "pair_prior_cnt": _count("sender paid this receiver {n} before", "time",
                             zero="first payment from the sender to this receiver"),
    "rev_pair_prior_cnt": _count("receiver paid the sender {n} before (money flowing back)", "time",
                                 zero="receiver has never paid the sender"),
    "src_distinct_out_total": _count("sender has paid {n} before", "different account"),
    "src_distinct_out_new_7d": _count("sender started paying {n} in the previous 7 days", "new account"),
    "dst_distinct_in_total": _count("receiver has been paid by {n} before", "different account"),
    "dst_distinct_in_new_7d": _count("receiver started receiving from {n} in the previous 7 days", "new account"),
    "cyc3_cnt": _count("payment closes {n} back to the sender within 7 days (receiver -> other -> sender)",
                       "3-step loop", zero="payment closes no 3-step loop"),
    "cyc4_cnt": _count("payment closes {n} back to the sender within 7 days", "4-step loop",
                       zero="payment closes no 4-step loop"),
    "gather_cnt": _count("{n} paying the receiver share a funding source with the sender (gather)",
                         "other account", "other accounts", zero="no other sender into the receiver shares a funding source with the sender"),
    "scatter_cnt": _count("{n} of the sender pay an account the receiver also pays (scatter)",
                          "other recipient", zero="no other recipient of the sender pays the same account as the receiver"),
    "src_age_min": _age("sender"),
    "dst_age_min": _age("receiver"),
    "amt_round_100": _flag("amount is a multiple of 100", "amount is not a multiple of 100"),
    "amt_round_1000": _flag("amount is a multiple of 1,000", "amount is not a multiple of 1,000"),
    "amt_whole": _flag("amount is a whole number", "amount has cents"),
    "amt_paid_recv_logratio": _logratio,
    "src_same_amt_7d": _count("sender sent this exact amount {n} in the previous 7 days", "time",
                              zero="sender has not sent this exact amount in the previous 7 days"),
    "dst_same_amt_7d": _count("receiver got this exact amount {n} in the previous 7 days", "time",
                              zero="receiver has not received this exact amount in the previous 7 days"),
    "same_bank": _flag("sender and receiver use the same bank", "sender and receiver use different banks"),
    "from_bank_out_1h": _count("sender's bank sent {n} in the previous hour", "payment"),
    "to_bank_in_1h": _count("receiver's bank received {n} in the previous hour", "payment"),
    "dst_distinct_out_total": _count("receiver has paid {n} before", "different account"),
    "src_distinct_in_total": _count("sender has been paid by {n} before", "different account"),
}


def describe(feature: str, value: Any) -> str:
    """Plain-language description of one feature value. Raises KeyError for unknown features."""
    text = DESCRIPTIONS[feature]
    if _missing(value) and feature not in _NAN_AWARE:
        return f"{feature} is missing"
    return text(value)


_NAN_AWARE = {"src_out_gap", "dst_in_gap", "src_in_gap", "src_age_min", "dst_age_min",
              "src_out_amt_dev_7d", "src_in_amt_dev_7d", "amt_paid_recv_logratio"}


def _plain_value(value: Any) -> Any:
    if _missing(value):
        return None
    f = float(value)
    return int(f) if f.is_integer() else round(f, 6)


@dataclass
class Explanation:
    """Everything the detector side of a case needs for one row."""
    detector: Detector
    contributions: list[ShapContribution]
    bias: float
    margin: float

    def why_flagged(self) -> WhyFlagged:
        return WhyFlagged(detector_explanation=list(self.contributions))


class WhyFlaggedExplainer:
    """Loads the deployed M4 booster and explains rows of its 52 features."""

    def __init__(self, booster, features: Sequence[str], threshold: float,
                 calibration: Optional[dict] = None, model_name: str = MODEL_NAME):
        self.booster = booster
        self.features = list(features)
        self.threshold = float(threshold)
        self.calibration = calibration
        self.model_name = model_name
        unknown = [f for f in self.features if f not in DESCRIPTIONS]
        if unknown:
            raise ValueError(f"no plain-language description for features: {unknown}")

    @classmethod
    def from_live_bundle(cls, live_dir: Path = LIVE) -> "WhyFlaggedExplainer":
        import xgboost as xgb

        live_dir = Path(live_dir)
        meta = json.loads((live_dir / "live_model.json").read_text())
        booster = xgb.Booster()
        booster.load_model(str(live_dir / f"xgboost_{meta['model']}.json"))
        if booster.feature_names and list(booster.feature_names) != meta["features"]:
            raise ValueError("booster feature order differs from live_model.json")
        cal_path = live_dir / f"calibration_{meta['model']}.json"
        calibration = json.loads(cal_path.read_text()) if cal_path.exists() else None
        return cls(booster, meta["features"], meta["review_threshold"], calibration, f"m4_{meta['model']}")

    def _matrix(self, X):
        import xgboost as xgb

        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        if X.shape[1] != len(self.features):
            raise ValueError(f"expected {len(self.features)} features, got {X.shape[1]}")
        return X, xgb.DMatrix(X, feature_names=self.features)

    def contributions(self, X) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(per-feature contributions, bias, margin) for each row; contributions + bias == margin."""
        X, dm = self._matrix(X)
        contribs = self.booster.predict(dm, pred_contribs=True)
        margin = self.booster.predict(dm, output_margin=True)
        return contribs[:, :-1], contribs[:, -1], margin

    def calibrate(self, score: float) -> Optional[float]:
        if not self.calibration:
            return None
        return float(np.interp(score, self.calibration["x"], self.calibration["y"]))

    def explain(self, X, top_k: int = 5) -> list[Explanation]:
        """Top ``top_k`` features pushing each row toward an alert, strongest first."""
        X, _ = self._matrix(X)
        contribs, bias, margin = self.contributions(X)
        out = []
        for row, c, b, m in zip(X, contribs, bias, margin):
            score = float(1.0 / (1.0 + math.exp(-float(m))))
            order = [i for i in np.argsort(-c, kind="stable") if c[i] > 0][:top_k]
            items = [ShapContribution(self.features[i], _plain_value(row[i]), round(float(c[i]), 6),
                                      describe(self.features[i], row[i])) for i in order]
            detector = Detector(model=self.model_name, score=score, threshold=self.threshold,
                                decision="SUSPICIOUS" if score >= self.threshold else "LEGITIMATE",
                                calibrated_probability=self.calibrate(score))
            out.append(Explanation(detector, items, float(b), float(m)))
        return out


def _demo(n: int, top_k: int) -> None:
    import pandas as pd

    explainer = WhyFlaggedExplainer.from_live_bundle()
    replay = pd.read_parquet(LIVE / "replay_v2_leakfree.parquet")
    X = replay[explainer.features].to_numpy(np.float32)
    _, _, margin = explainer.contributions(X)
    alerts = np.flatnonzero(1.0 / (1.0 + np.exp(-margin)) >= explainer.threshold)
    print(f"replay window: {len(replay):,} payments, {len(alerts)} alerts at threshold {explainer.threshold:.4f}\n")
    for idx, exp in zip(alerts[:n], explainer.explain(X[alerts[:n]], top_k)):
        r = replay.iloc[idx]
        d = exp.detector
        print(f"{r['Timestamp']}  {r['src_acct']} -> {r['dst_acct']}  {r['Amount Paid']:,.2f} "
              f"{r['Payment Currency']} by {r['Payment Format']}")
        print(f"  score {d.score:.3f}  calibrated {d.calibrated_probability:.0%}  "
              f"(bias {exp.bias:+.2f} + contributions = margin {exp.margin:+.2f})")
        for c in exp.contributions:
            print(f"    {c.shap:+.2f}  {c.plain}   [{c.feature}={c.value}]")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-n", type=int, default=3, help="number of alerts to print")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    _demo(args.n, args.top_k)
