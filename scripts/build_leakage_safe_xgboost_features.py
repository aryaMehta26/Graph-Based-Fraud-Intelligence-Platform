"""Build leakage-safe degree/count/amount features across chronological splits."""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.temporal_graph_features import (
    CORRECTED_HISTORICAL_FEATURE_SCHEMA,
    TEMPORAL_GRAPH_FEATURES,
    write_point_in_time_features_parquet,
)


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
OUTPUT = ROOT / "artifacts/xgboost_leakage_safe"
SPLITS = ("train", "val", "test")
TABULAR_FEATURES = (
    "log_amount", "is_ACH", "is_Cheque", "is_CC", "is_Wire", "is_Bitcoin",
    "hour", "dow", "is_weekend", "is_cross_currency", "amount_bucket",
)
TARGET = "Is Laundering"


def boundary(path: Path) -> tuple[pd.Timestamp, pd.Timestamp, int]:
    parquet = pq.ParquetFile(path)
    first = next(parquet.iter_batches(batch_size=1, columns=["Timestamp"])).to_pandas()
    last = None
    for batch in parquet.iter_batches(batch_size=100_000, columns=["Timestamp"]):
        last = batch.to_pandas()
    return (
        pd.Timestamp(first["Timestamp"].iloc[0]),
        pd.Timestamp(last["Timestamp"].iloc[-1]),
        parquet.metadata.num_rows,
    )


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    states = None
    summaries = {}
    boundaries = {}
    for split in SPLITS:
        source = PROCESSED / f"split_{split}.parquet"
        destination = OUTPUT / f"split_{split}_historical_features.parquet"
        checkpoint = OUTPUT / f"split_{split}_checkpoint.json"
        first, last, rows = boundary(source)
        boundaries[split] = {"first": str(first), "last": str(last), "rows": rows}
        if split != "train" and first < pd.Timestamp(
            boundaries["train" if split == "val" else "val"]["last"]
        ):
            raise ValueError(f"Chronological boundary overlap detected for {split}")
        result = write_point_in_time_features_parquet(
            source,
            destination,
            batch_size=250_000,
            checkpoint_path=checkpoint,
            initial_states=states,
            return_state=True,
        )
        states = result.pop("final_states")
        summaries[split] = result
        print(json.dumps({"split": split, **result}, default=str), flush=True)

    schema = {
        "schema_name": CORRECTED_HISTORICAL_FEATURE_SCHEMA.replace("community", "degree"),
        "base_schema_version": CORRECTED_HISTORICAL_FEATURE_SCHEMA,
        "tabular_features": list(TABULAR_FEATURES),
        "historical_features": list(TEMPORAL_GRAPH_FEATURES),
        "model_features": list(TABULAR_FEATURES) + list(TEMPORAL_GRAPH_FEATURES),
        "target": TARGET,
        "community_features_included": False,
        "fraud_rate_features_included": False,
        "strict_before_timestamp": True,
        "same_timestamp_shared_state": True,
        "chronological_boundaries": boundaries,
        "split_summaries": summaries,
        "elapsed_seconds": time.perf_counter() - started,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024),
    }
    (OUTPUT / "feature_schema.json").write_text(json.dumps(schema, indent=2, default=str))
    print(json.dumps(schema, indent=2, default=str))


if __name__ == "__main__":
    main()
