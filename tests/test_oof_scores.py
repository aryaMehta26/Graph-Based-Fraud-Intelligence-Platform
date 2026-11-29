"""Tests for #39 helpers: fold usability and threshold counts."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "v3"))
from oof_scores import at_threshold, usable_mask  # noqa: E402


def test_usable_mask_skips_folds_trained_on_too_little_history():
    folds = [{"fold": 1, "score_rows": [10, 20]}, {"fold": 2, "score_rows": [20, 30]}, {"fold": 3, "score_rows": [30, 40]}]
    m = usable_mask(folds, 40, min_fold=2)
    assert m.sum() == 20 and not m[:20].any() and m[20:].all()
    assert usable_mask(folds, 40, min_fold=1).sum() == 30


def test_at_threshold_counts():
    y = np.array([1, 1, 0, 0, 1])
    p = np.array([0.9, 0.2, 0.8, 0.1, 0.95])
    r = at_threshold(y, p, 0.5)
    assert (r["alerts"], r["tp"], r["fp"]) == (3, 2, 1)
    assert r["precision"] == 2 / 3 and r["recall"] == 2 / 3
