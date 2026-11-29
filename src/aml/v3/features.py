"""Load the 52 deployed M4 features for a split, in the split's row order.

Feature files are local only (gitignored), written by experiments/clean_split and
experiments/pattern_features. They hold one row per transaction in the same order as
split_{train,val,test}.parquet.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TABULAR = ["log_amount", "is_ACH", "is_Cheque", "is_CC", "is_Wire", "is_Bitcoin",
           "hour", "dow", "is_weekend", "is_cross_currency", "amount_bucket"]


def feature_files(root: Path, split: str) -> list[Path]:
    root = Path(root)
    pf = root / "experiments" / "pattern_features" / "data"
    return [root / "experiments" / "clean_split" / "data" / "processed" / f"{split}_graph_enriched.parquet",
            pf / f"pattern_{split}.parquet", pf / f"extra_{split}.parquet"]


def _column_sources(root: Path, split: str, features: Sequence[str]) -> dict[str, Path]:
    where: dict[str, Path] = {}
    for path in feature_files(root, split):
        names = set(pq.ParquetFile(path).schema.names)
        tabular_only = not path.name.startswith(("pattern", "extra"))
        for f in features:
            if f in names and f not in where and (not tabular_only or f in TABULAR):
                where[f] = path
    missing = [f for f in features if f not in where]
    if missing:
        raise FileNotFoundError(f"features not found for split {split}: {missing}")
    return where


def load_features(root: Path, split: str, features: Sequence[str],
                  rows: Optional[np.ndarray] = None) -> np.ndarray:
    """float32 matrix (rows x features). Reads one column at a time so a row subset of the
    22M-row train split never holds the full table in memory."""
    where = _column_sources(root, split, features)
    n = pq.ParquetFile(where[features[0]]).metadata.num_rows
    take = None if rows is None else np.asarray(rows, dtype=np.int64)
    out = np.empty((n if take is None else len(take), len(features)), np.float32)
    for j, f in enumerate(features):
        col = pd.read_parquet(where[f], columns=[f])[f]
        if f == "amount_bucket":
            col = col.astype("category").cat.codes  # training-time codes, as in train_v2.py
        values = col.to_numpy(np.float32)
        out[:, j] = values if take is None else values[take]
    return out
