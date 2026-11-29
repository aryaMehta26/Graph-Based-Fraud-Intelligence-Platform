"""Analyze frozen XGBoost operating thresholds without retraining."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from xgboost import Booster, DMatrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.threshold_analysis import evaluate_thresholds, select_operating_points, threshold_metrics


TABULAR_FEATURES = [
    "log_amount", "is_ACH", "is_Cheque", "is_CC", "is_Wire", "is_Bitcoin",
    "hour", "dow", "is_weekend", "is_cross_currency", "amount_bucket",
]
GRAPH_FEATURES = [
    "src_out_degree", "src_in_degree", "src_total_degree", "src_degree_centrality",
    "dst_out_degree", "dst_in_degree", "dst_total_degree", "dst_degree_centrality",
    "src_community_size", "src_community_fraud_rate", "dst_community_size", "dst_community_fraud_rate",
]
CONFIGS = {
    "baseline": {
        "model": Path("data/models/xgboost_baseline.json"),
        "val": Path("data/processed/split_val.parquet"),
        "test": Path("data/processed/split_test.parquet"),
        "features": TABULAR_FEATURES,
    },
    "graph_enhanced": {
        "model": Path("data/models/xgboost_graph_enhanced.json"),
        "val": Path("data/processed/val_graph_enriched.parquet"),
        "test": Path("data/processed/test_graph_enriched.parquet"),
        "features": TABULAR_FEATURES + GRAPH_FEATURES,
    },
}


AMOUNT_BUCKETS = ["<100", "100-500", "500-1K", "1K-5K", "5K-10K", "10K-50K", "50K-100K", "100K-1M", "1M-1B", ">1B"]


def file_fingerprint(path: Path) -> dict:
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "bytes": stat.st_size, "sha256": digest.hexdigest()}


def schema_fingerprint(features: list[str]) -> str:
    return hashlib.sha256(json.dumps(features, separators=(",", ":")).encode()).hexdigest()


def verify_schema(model: Booster, features: list[str], path: Path) -> dict:
    expected = list(model.feature_names or [])
    if expected != features:
        raise ValueError(f"Feature schema mismatch for {path}: model={expected}, configured={features}")
    parquet_schema = set(pq.ParquetFile(path).schema.names)
    missing = [feature for feature in features + ["Is Laundering", "Timestamp"] if feature not in parquet_schema]
    if missing:
        raise ValueError(f"Dataset {path} is missing required columns: {missing}")
    return {"model_features": expected, "dataset_columns_verified": True, "schema_sha256": schema_fingerprint(features)}


def _batch_frame(batch, features: list[str]) -> tuple[np.ndarray, np.ndarray, pd.Timestamp, pd.Timestamp]:
    frame = batch.to_pandas()
    frame["amount_bucket"] = pd.Categorical(frame["amount_bucket"], categories=AMOUNT_BUCKETS).codes
    x = frame[features].astype("float32").to_numpy()
    y = frame["Is Laundering"].astype("int8").to_numpy()
    timestamps = pd.to_datetime(frame["Timestamp"])
    return x, y, timestamps.min(), timestamps.max()


def score_split(model: Booster, path: Path, features: list[str], output_path: Path, chunk_rows: int = 250_000) -> dict:
    parquet = pq.ParquetFile(path)
    labels = np.empty(parquet.metadata.num_rows, dtype=np.int8)
    probabilities = np.empty(parquet.metadata.num_rows, dtype=np.float32)
    offset = 0
    min_time = max_time = None
    started = time.perf_counter()
    for batch_index, batch in enumerate(parquet.iter_batches(batch_size=chunk_rows, columns=features + ["Is Laundering", "Timestamp"])):
        x, y, batch_min, batch_max = _batch_frame(batch, features)
        end = offset + len(y)
        probabilities[offset:end] = model.predict(DMatrix(x, feature_names=features))
        labels[offset:end] = y
        offset = end
        min_time = batch_min if min_time is None or batch_min < min_time else min_time
        max_time = batch_max if max_time is None or batch_max > max_time else max_time
        if batch_index == 0 or (batch_index + 1) % 4 == 0 or offset == parquet.metadata.num_rows:
            elapsed = time.perf_counter() - started
            print(f"  {path.name}: {offset:,}/{parquet.metadata.num_rows:,} rows ({offset / parquet.metadata.num_rows:.1%}) in {elapsed:.1f}s", flush=True)
    np.savez_compressed(output_path, y_true=labels, y_prob=probabilities)
    return {"rows": int(offset), "positives": int(labels.sum()), "min_timestamp": str(min_time), "max_timestamp": str(max_time), "elapsed_seconds": time.perf_counter() - started}


def average_precision(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    order = np.argsort(-y_prob, kind="mergesort")
    y = y_true[order]
    positives = int(y.sum())
    if positives == 0:
        return 0.0
    cumulative = np.cumsum(y)
    precision = cumulative / np.arange(1, len(y) + 1)
    return float(precision[y == 1].sum() / positives)


def roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    positives = int(y_true.sum())
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        return 0.0
    ranks = pd.Series(y_prob).rank(method="average").to_numpy()
    return float((ranks[y_true == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def plot_threshold_curves(rows: list[dict], output: Path, title: str) -> None:
    frame = pd.DataFrame(rows).sort_values("threshold")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for metric, color in [("precision", "#1e88e5"), ("recall", "#e53935"), ("f1", "#43a047")]:
        axes[0].plot(frame["threshold"], frame[metric], label=metric.upper(), color=color)
    axes[0].set(xlabel="Threshold", ylabel="Score", title="Precision / Recall / F1")
    axes[0].grid(alpha=0.25); axes[0].legend()
    axes[1].plot(frame["threshold"], frame["alert_volume"], color="#7b1fa2")
    axes[1].set(xlabel="Threshold", ylabel="Flagged transactions", title="Alert volume")
    axes[1].grid(alpha=0.25)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_pr_curve(y_true: np.ndarray, y_prob: np.ndarray, output: Path, title: str) -> None:
    order = np.argsort(-y_prob, kind="mergesort")
    y = y_true[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(y.sum()), 1)
    step = max(1, len(recall) // 5000)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall[::step], precision[::step], color="#1e88e5", label=f"PR-AUC = {average_precision(y_true, y_prob):.4f}")
    ax.axhline(y_true.mean(), color="gray", linestyle="--", label="Random baseline")
    ax.set(xlabel="Recall", ylabel="Precision", title=title)
    ax.grid(alpha=0.25); ax.legend()
    fig.tight_layout(); fig.savefig(output, dpi=150); plt.close(fig)


def analyze_model(name: str, root: Path, output_dir: Path) -> dict:
    config = CONFIGS[name]
    model = Booster()
    model.load_model(str(root / config["model"]))
    validation_schema = verify_schema(model, config["features"], root / config["val"])
    test_schema = verify_schema(model, config["features"], root / config["test"])
    val_artifact = output_dir / f"{name}_validation_predictions.npz"
    test_artifact = output_dir / f"{name}_test_predictions.npz"
    val_info = score_split(model, root / config["val"], config["features"], val_artifact)
    test_info = score_split(model, root / config["test"], config["features"], test_artifact)
    with np.load(val_artifact) as saved_val:
        y_val, p_val = saved_val["y_true"], saved_val["y_prob"]
    with np.load(test_artifact) as saved_test:
        y_test, p_test = saved_test["y_true"], saved_test["y_prob"]
    if pd.Timestamp(val_info["max_timestamp"]) > pd.Timestamp(test_info["min_timestamp"]):
        raise ValueError("Validation/test chronological ordering is invalid")
    operating = select_operating_points(y_val, p_val)
    selected_test = {}
    for label, row in operating.items():
        if isinstance(row, dict) and "threshold" in row:
            selected_test[label] = threshold_metrics(y_test, p_test, row["threshold"])
    curve_rows = evaluate_thresholds(y_val, p_val)
    plot_threshold_curves(curve_rows, output_dir / f"{name}_threshold_curves.png", f"{name} validation thresholds")
    plot_pr_curve(y_val, p_val, output_dir / f"{name}_precision_recall.png", f"{name} validation precision-recall")
    return {
        "model": name,
        "model_artifact": str(config["model"]),
        "validation": {**val_info, "operating_points": operating, "pr_auc": average_precision(y_val, p_val), "roc_auc": roc_auc(y_val, p_val)},
        "untouched_test_at_validation_selected_thresholds": selected_test,
        "test": {**test_info, "pr_auc": average_precision(y_test, p_test), "roc_auc": roc_auc(y_test, p_test)},
        "schema": {"validation": validation_schema, "test": test_schema},
        "prediction_artifacts": {"validation": file_fingerprint(val_artifact), "test": file_fingerprint(test_artifact)},
        "model_artifact": file_fingerprint(root / config["model"]),
        "dataset_artifacts": {"validation": file_fingerprint(root / config["val"]), "test": file_fingerprint(root / config["test"])},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["baseline", "graph_enhanced", "both"], default="both")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/xgboost_threshold_analysis"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    names = ["baseline", "graph_enhanced"] if args.model == "both" else [args.model]
    result = {
        "method": "validation-only threshold selection; no retraining; original artifacts unchanged",
        "models": [analyze_model(name, root, output_dir) for name in names],
    }
    (output_dir / "threshold_analysis.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
