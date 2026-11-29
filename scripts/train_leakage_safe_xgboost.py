"""Train leakage-safe XGBoost candidates without touching production models."""
from __future__ import annotations

import argparse
import gc
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/xgboost_leakage_safe"
TABULAR = [
    "log_amount", "is_ACH", "is_Cheque", "is_CC", "is_Wire", "is_Bitcoin",
    "hour", "dow", "is_weekend", "is_cross_currency", "amount_bucket",
]
HISTORICAL = [
    "src_out_degree", "src_in_degree", "src_total_degree", "src_degree_centrality",
    "dst_out_degree", "dst_in_degree", "dst_total_degree", "dst_degree_centrality",
    "src_hist_tx_count", "dst_hist_tx_count", "src_hist_amount_sum", "dst_hist_amount_sum",
]
FEATURES = TABULAR + HISTORICAL
TARGET = "Is Laundering"
AMOUNT_BUCKET_CODES = {
    "<100": 0, "100-500": 1, "500-1K": 2, "1K-5K": 3, "5K-10K": 4,
    "10K-50K": 5, "50K-100K": 6, "100K-1M": 7, "1M-1B": 8, ">1B": 9,
}
WEIGHTS = {"spw_904": 904.0, "spw_300": 300.0, "spw_100": 100.0, "spw_1": 1.0}


def load(path: Path, limit: int | None = None):
    parquet = pq.ParquetFile(path)
    frames = []
    remaining = limit
    for batch in parquet.iter_batches(batch_size=250_000, columns=FEATURES + [TARGET]):
        frame = batch.to_pandas()
        if remaining is not None and len(frame) > remaining:
            frame = frame.iloc[:remaining]
        frames.append(frame)
        if remaining is not None:
            remaining -= len(frame)
            if remaining <= 0:
                break
    frame = pd.concat(frames, ignore_index=True)
    frame["amount_bucket"] = frame["amount_bucket"].astype(str).map(AMOUNT_BUCKET_CODES).fillna(-1)
    return frame[FEATURES].to_numpy(dtype=np.float32), frame[TARGET].to_numpy(dtype=np.float32)


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(-p, kind="mergesort")
    truth = y[order].astype(np.int8)
    positives = truth.sum()
    if positives == 0:
        return 0.0
    cumulative = np.cumsum(truth)
    return float(np.sum((cumulative / np.arange(1, len(truth) + 1)) * truth) / positives)


def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(order) + 1)
    positives = y == 1
    negatives = ~positives
    n_pos, n_neg = positives.sum(), negatives.sum()
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)) if n_pos and n_neg else 0.0


def threshold_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = p >= threshold
    tp = int(np.sum(pred & (y == 1))); fp = int(np.sum(pred & (y == 0)))
    tn = int(np.sum(~pred & (y == 0))); fn = int(np.sum(~pred & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    f2 = 5 * precision * recall / (4 * precision + recall) if 4 * precision + recall else 0.0
    return {"threshold": threshold, "accuracy": (tp + tn) / len(y), "precision": precision, "recall": recall,
            "f1": f1, "f2": f2, "specificity": tn / (tn + fp) if tn + fp else 0.0,
            "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
            "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0,
            "true_positives": tp, "false_positives": fp, "true_negatives": tn, "false_negatives": fn,
            "alerts": int(pred.sum()), "alert_rate": float(pred.mean())}


def select_threshold(y: np.ndarray, p: np.ndarray, objective: str) -> float:
    candidates = np.unique(np.quantile(p, np.linspace(0, 1, 2001)))
    if objective == "f1":
        return float(max(candidates, key=lambda t: threshold_metrics(y, p, float(t))["f1"]))
    if objective == "f2":
        return float(max(candidates, key=lambda t: threshold_metrics(y, p, float(t))["f2"]))
    target = 0.95 if objective == "precision_at_95_recall" else 0.90
    feasible = [float(t) for t in candidates if threshold_metrics(y, p, float(t))["recall"] >= target]
    if not feasible:
        return float(candidates[0])
    return max(feasible, key=lambda t: threshold_metrics(y, p, t)["precision"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=None, help="Use only the first N rows for a pilot")
    parser.add_argument("--weights", default="1,300,1058.139", help="Comma-separated scale_pos_weight values")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    suffix = f"pilot_{args.rows}" if args.rows else "full"
    out = Path(args.output_dir) if args.output_dir else ARTIFACTS / f"models_{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    train_path = ARTIFACTS / "split_train_historical_features.parquet"
    val_path = ARTIFACTS / "split_val_historical_features.parquet"
    test_path = ARTIFACTS / "split_test_historical_features.parquet"
    x_train, y_train = load(train_path, args.rows)
    x_val, y_val = load(val_path, args.rows)
    x_test, y_test = load(test_path, args.rows)
    actual_ratio = float((y_train == 0).sum() / (y_train == 1).sum())
    requested_weights = [float(value.strip()) for value in args.weights.split(",") if value.strip()]
    weights = {f"spw_{str(value).replace('.', '_')}": value for value in requested_weights}
    if args.rows is not None and "spw_actual" not in weights:
        weights["spw_actual_observed_prefix"] = actual_ratio
    results = {"rows": {"train": len(y_train), "val": len(y_val), "test": len(y_test)}, "actual_train_ratio": actual_ratio, "models": {}}
    for name, scale in weights.items():
        started = time.perf_counter()
        dtrain = xgb.DMatrix(x_train, label=y_train, feature_names=FEATURES)
        dval = xgb.DMatrix(x_val, label=y_val, feature_names=FEATURES)
        dtest = xgb.DMatrix(x_test, label=y_test, feature_names=FEATURES)
        params = {"objective": "binary:logistic", "eval_metric": ["aucpr", "logloss"], "tree_method": "hist",
                  "max_depth": 6, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8,
                  "scale_pos_weight": scale, "seed": 42, "nthread": -1}
        evals_result = {}
        model = xgb.train(params, dtrain, num_boost_round=500, evals=[(dtrain, "train"), (dval, "val")],
                          evals_result=evals_result, early_stopping_rounds=20, verbose_eval=False)
        p_train = model.predict(dtrain); p_val = model.predict(dval); p_test = model.predict(dtest)
        threshold = select_threshold(y_val, p_val, "f1")
        record = {
            "scale_pos_weight": scale, "best_iteration": int(model.best_iteration),
            "training_seconds": time.perf_counter() - started, "training_history": evals_result,
            "train": {"pr_auc": average_precision(y_train, p_train), "roc_auc": roc_auc(y_train, p_train)},
            "validation": {"pr_auc": average_precision(y_val, p_val), "roc_auc": roc_auc(y_val, p_val),
                           "thresholds": {key: {**threshold_metrics(y_val, p_val, select_threshold(y_val, p_val, key))}
                                          for key in ("f1", "f2", "precision_at_90_recall", "precision_at_95_recall")}},
            "test": {"pr_auc": average_precision(y_test, p_test), "roc_auc": roc_auc(y_test, p_test),
                     "threshold_metrics": threshold_metrics(y_test, p_test, threshold)},
        }
        model.save_model(out / f"{name}.json")
        np.save(out / f"{name}_validation_probabilities.npy", p_val)
        np.save(out / f"{name}_test_probabilities.npy", p_test)
        (out / f"{name}_metrics.json").write_text(json.dumps(record, indent=2))
        results["models"][name] = record
        print(json.dumps({"model": name, "scale_pos_weight": scale, "val_pr_auc": record["validation"]["pr_auc"],
                          "test_pr_auc": record["test"]["pr_auc"], "best_iteration": record["best_iteration"],
                          "seconds": record["training_seconds"]}), flush=True)
        del dtrain, dval, dtest, model, p_train, p_val, p_test
        gc.collect()
    results["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    (out / "summary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
