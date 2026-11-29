"""Run a bounded point-in-time graph/community feature pilot."""
from __future__ import annotations

import json
from pathlib import Path
import resource
import sys
import tempfile
import time

import pyarrow.parquet as pq
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.temporal_graph_features import (
    apply_historical_community_snapshots,
    build_historical_leiden_snapshots_parquet,
    build_point_in_time_features,
    write_point_in_time_features_parquet,
    CORRECTED_HISTORICAL_FEATURE_SCHEMA,
    CORRECTED_HISTORICAL_FEATURES,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/split_train.parquet"
ORIGINAL = ROOT / "data/processed/train_graph_enriched.parquet"
OUTPUT = ROOT / "artifacts/temporal_graph_pilot/pilot_1m_summary.json"
PILOT_ROWS = 1_000_000
PILOT_TAG = "1m"
BASE_COLUMNS = ["Timestamp", "src_acct", "dst_acct", "Amount Paid"]
ORIGINAL_COLUMNS = [
    "src_out_degree", "src_in_degree", "src_total_degree", "src_degree_centrality",
    "dst_out_degree", "dst_in_degree", "dst_total_degree", "dst_degree_centrality",
    "src_community_size", "src_community_fraud_rate", "dst_community_size", "dst_community_fraud_rate",
]


def first_rows(path: Path, columns: list[str], count: int = PILOT_ROWS):
    parquet = pq.ParquetFile(path)
    rows = next(parquet.iter_batches(batch_size=count, columns=columns)).to_pandas()
    return rows.iloc[:count].reset_index(drop=True)


def main() -> None:
    source = first_rows(SOURCE, BASE_COLUMNS, PILOT_ROWS)
    original = first_rows(ORIGINAL, ORIGINAL_COLUMNS, PILOT_ROWS)
    started = time.perf_counter()
    corrected = build_point_in_time_features(source)
    elapsed = time.perf_counter() - started
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp_dir:
        pilot_input = Path(temp_dir) / "pilot_input.parquet"
        import pyarrow as pa
        pilot_table = pa.Table.from_pandas(source, preserve_index=False)
        import pyarrow.parquet as pq
        pq.write_table(pilot_table, pilot_input, row_group_size=20_000)
        pilot_min = source["Timestamp"].min()
        pilot_max = source["Timestamp"].max()
        day = str(pd.to_datetime(pilot_min, format="mixed").date())
        snapshot_cutoffs = [f"{day} 00:02:00", f"{day} 00:08:00", f"{day} 00:16:00"]
        snapshots = build_historical_leiden_snapshots_parquet(
            pilot_input, snapshot_cutoffs, batch_size=20_000,
            output_path=OUTPUT.parent / f"pilot_{PILOT_TAG}_community_snapshots.json",
        )
        chunked_output = OUTPUT.parent / f"pilot_{PILOT_TAG}_chunked_features.parquet"
        chunked_summary = write_point_in_time_features_parquet(
            pilot_input, chunked_output, batch_size=20_000,
            checkpoint_path=OUTPUT.parent / f"pilot_{PILOT_TAG}_checkpoint.json",
            snapshots=snapshots,
        )
        chunked = pq.read_table(chunked_output).to_pandas()
        chunked_matches_prototype = chunked[["src_out_degree", "src_in_degree", "dst_out_degree", "dst_in_degree"]].equals(corrected[["src_out_degree", "src_in_degree", "dst_out_degree", "dst_in_degree"]])
        community_coverage = float(chunked["community_snapshot_available"].mean()) if len(chunked) else 0.0
        assignment_coverage = float(chunked[["src_community_id", "dst_community_id"]].notna().any(axis=1).mean()) if len(chunked) else 0.0
        latest_assignments = snapshots[-1].get("assignments", {}) if snapshots else {}
        interval_coverage = []
        for index, cutoff in enumerate(snapshot_cutoffs):
            start = pd.Timestamp(cutoff)
            end = pd.Timestamp(snapshot_cutoffs[index + 1]) if index + 1 < len(snapshot_cutoffs) else None
            timestamps = pd.to_datetime(chunked["Timestamp"], format="mixed")
            mask = timestamps >= start
            if end is not None:
                mask &= timestamps < end
            interval = chunked.loc[mask]
            interval_coverage.append({
                "interval_start": str(start),
                "interval_end": str(end) if end is not None else None,
                "rows": len(interval),
                "snapshot_available_rate": float(interval["community_snapshot_available"].mean()) if len(interval) else 0.0,
                "account_assignment_rate": float(interval[["src_community_id", "dst_community_id"]].notna().any(axis=1).mean()) if len(interval) else 0.0,
                "unassigned_account_rate": float(interval[["src_community_id", "dst_community_id"]].isna().all(axis=1).mean()) if len(interval) else 0.0,
            })
        timestamps = pd.to_datetime(chunked["Timestamp"], format="mixed")
        before_first = timestamps < pd.Timestamp(snapshot_cutoffs[0])
        after_latest = timestamps >= pd.Timestamp(snapshot_cutoffs[-1])
        pre_first_assignment_rate = float(chunked.loc[before_first, ["src_community_id", "dst_community_id"]].notna().any(axis=1).mean()) if before_first.any() else 0.0
        post_latest_unseen_rate = float(chunked.loc[after_latest, ["src_community_id", "dst_community_id"]].isna().any(axis=1).mean()) if after_latest.any() else 0.0
    comparable = [column for column in ORIGINAL_COLUMNS if column in corrected]
    missing_original_columns = [column for column in ORIGINAL_COLUMNS if column not in corrected]
    summary = {
        "rows": len(source),
        "source": str(SOURCE),
        "original_feature_source": str(ORIGINAL),
        "elapsed_seconds": elapsed,
        "chunked_summary": chunked_summary,
        "chunked_matches_in_memory_prototype": chunked_matches_prototype,
        "feature_schema": CORRECTED_HISTORICAL_FEATURE_SCHEMA,
        "feature_columns": list(CORRECTED_HISTORICAL_FEATURES),
        "pilot_rows": PILOT_ROWS,
        "community_snapshot_cutoffs": snapshot_cutoffs,
        "coverage_by_snapshot_interval": interval_coverage,
        "rows_before_first_snapshot": int(before_first.sum()),
        "pre_first_snapshot_assignment_rate": pre_first_assignment_rate,
        "post_latest_snapshot_unseen_account_rate": post_latest_unseen_rate,
        "community_snapshot_count": len(snapshots),
        "community_count": len({item["community_id"] for item in snapshots[0]["assignments"].values()}) if snapshots else 0,
        "community_snapshot_coverage": community_coverage,
        "community_assignment_coverage": assignment_coverage,
        "missing_community_rate": 1.0 - assignment_coverage,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024),
        "corrected_features": list(CORRECTED_HISTORICAL_FEATURES),
        "community_fraud_rate_features_excluded": [
            "src_community_fraud_rate", "dst_community_fraud_rate"
        ],
        "historical_community_size_features_integrated": [
            "src_community_size", "dst_community_size"
        ],
        "snapshot_statistics": [
            {
                "effective_at": item["effective_at"],
                "historical_transactions": item.get("historical_transactions", 0),
                "unique_directed_pairs": item.get("unique_directed_pairs", 0),
                "unique_undirected_pairs": item.get("unique_undirected_pairs", 0),
                "communities": len({a["community_id"] for a in item.get("assignments", {}).values()}),
            }
            for item in snapshots
        ],
        "new_historical_features": ["src_hist_tx_count", "dst_hist_tx_count", "src_hist_amount_sum", "dst_hist_amount_sum"],
        "original_vs_corrected_mean_absolute_difference": {
            column: float((original[column] - corrected[column]).abs().mean()) for column in comparable
        },
        "same_timestamp_policy": "strictly before timestamp; same-timestamp rows are scored against one shared pre-timestamp state",
        "labels_used_by_builder": False,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
