"""Real-data check for #42: explain every M4 alert of the clean test period.

Checks, on the full test split (not the replay window):
  1. scores from the deployed booster equal the stored evaluation scores
  2. the alert count at the review threshold matches live_model.json (2,859)
  3. bias + contributions == margin for every alert (pred_contribs is exact)
  4. every feature value of every alert gets a plain-language description
  5. every why_flagged block and detector validates against the v3 schema

Needs the local feature files (gitignored):
  experiments/clean_split/data/processed/test_graph_enriched.parquet
  experiments/pattern_features/data/{pattern,extra}_test.parquet
  experiments/pattern_features/data/scores/v2_leakfree_test.npy

    python scripts/v3/check_why_flagged.py [--root REPO]
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.aml.v3.why_flagged import WhyFlaggedExplainer, describe  # noqa: E402

TABULAR = ["log_amount", "is_ACH", "is_Cheque", "is_CC", "is_Wire", "is_Bitcoin",
           "hour", "dow", "is_weekend", "is_cross_currency", "amount_bucket"]


def load_test(data_root: Path, features: list[str]) -> np.ndarray:
    pf = data_root / "experiments" / "pattern_features" / "data"
    sources = [data_root / "experiments" / "clean_split" / "data" / "processed" / "test_graph_enriched.parquet",
               pf / "pattern_test.parquet", pf / "extra_test.parquet"]
    blocks, taken = [], set()
    for path in sources:
        have = set(pq.ParquetFile(path).schema.names)
        want = [f for f in features if f in have and f not in taken
                and (path.name.startswith(("pattern", "extra")) or f in TABULAR)]
        taken.update(want)
        if not want:
            continue
        df = pd.read_parquet(path, columns=want)
        if "amount_bucket" in df:
            df["amount_bucket"] = df["amount_bucket"].astype("category").cat.codes
        blocks.append(df)
    df = pd.concat(blocks, axis=1)
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise SystemExit(f"features not found in the test files: {missing}")
    return df[features].to_numpy(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT, help="repo folder that holds the local feature files")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    t0 = time.time()

    explainer = WhyFlaggedExplainer.from_live_bundle(ROOT / "data" / "live")
    meta = json.loads((ROOT / "data" / "live" / "live_model.json").read_text())
    X = load_test(args.root, explainer.features)
    print(f"test rows {len(X):,}, features {X.shape[1]}  ({time.time() - t0:.0f}s)")

    import xgboost as xgb
    score = explainer.booster.predict(xgb.DMatrix(X, feature_names=explainer.features))
    stored_path = args.root / "experiments" / "pattern_features" / "data" / "scores" / "v2_leakfree_test.npy"
    failures = []
    if stored_path.exists():
        stored = np.load(stored_path)
        diff = float(np.max(np.abs(score - stored))) if len(stored) == len(score) else float("inf")
        print(f"1. max |score - stored evaluation score| = {diff:.2e}")
        if diff > 1e-6:
            failures.append("scores differ from the stored evaluation scores")
    else:
        print("1. stored scores not found, skipped")

    alerts = np.flatnonzero(score >= explainer.threshold)
    expected = meta["test_metrics"]["at_thresholds"]["f1_optimal_on_val"]["alerts"]
    print(f"2. alerts at {explainer.threshold:.4f}: {len(alerts):,} (live_model.json says {expected:,})")
    if len(alerts) != expected:
        failures.append("alert count differs from live_model.json")

    contribs, bias, margin = explainer.contributions(X[alerts])
    err = float(np.max(np.abs(contribs.sum(1) + bias - margin)))
    print(f"3. max |bias + sum(contributions) - margin| = {err:.2e}")
    if err > 1e-3:
        failures.append("contributions do not add up to the margin")

    bad_text = [(f, float(v)) for row in X[alerts] for f, v in zip(explainer.features, row)
                if not describe(f, v) or describe(f, v).endswith("is missing")]
    print(f"4. feature values without a plain description: {len(bad_text)}")
    if bad_text:
        failures.append(f"undescribed values, e.g. {bad_text[:3]}")

    explanations = explainer.explain(X[alerts], args.top_k)
    schema_errors = [e for x in explanations for e in x.detector.validate() + [m for c in x.contributions for m in c.validate()]]
    empty = sum(1 for x in explanations if not x.contributions)
    print(f"5. schema errors: {len(schema_errors)}, alerts with no positive contribution: {empty}")
    if schema_errors or empty:
        failures.append("schema errors or empty why_flagged blocks")

    top1 = collections.Counter(x.contributions[0].feature for x in explanations)
    anywhere = collections.Counter(c.feature for x in explanations for c in x.contributions)
    print(f"\nmost common top reason (of {len(explanations):,} alerts):")
    for f, k in top1.most_common(8):
        print(f"  {k:5,}  {f:24s} in top {args.top_k}: {anywhere[f]:,}")

    print(f"\n{'PASS' if not failures else 'FAIL: ' + '; '.join(failures)}  ({time.time() - t0:.0f}s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
