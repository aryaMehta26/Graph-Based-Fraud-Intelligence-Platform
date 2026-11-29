"""Evaluator-only ground truth for cases (#38): label, IBM pattern and attempt id.

The IBM pattern file (HI-Medium_Patterns.txt, Altman et al. 2023) lists 2,756 laundering
attempts as blocks of transactions. A laundering row of the clean split is matched to an
attempt on (minute, from bank, from account, to bank, to account, amount paid in cents).
Laundering rows that match no attempt are the simulator's undocumented laundering; they keep
``pattern=None``. Attempts after Sep 16 fall in the held-out tail and do not match.

Nothing here is ever passed to the case builder or the model.
"""
from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .history import PointInTimeStore
from .schemas import CaseLabels

DEFAULT_PATTERN_FILE = Path(os.getenv(
    "AML_PATTERN_FILE",
    Path.home() / ".cache/kagglehub/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
                  "/versions/8/HI-Medium_Patterns.txt"))


def parse_pattern_file(path: Path) -> pd.DataFrame:
    """One row per listed transaction: attempt_id, pattern, minute, banks, accounts, cents."""
    rows, attempt, pattern = [], -1, None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("BEGIN LAUNDERING ATTEMPT"):
                attempt += 1
                pattern = line.split("-", 1)[1].split(":")[0].strip().replace("-", "_")
                continue
            if line.startswith("END LAUNDERING ATTEMPT"):
                pattern = None
                continue
            if pattern is None:
                raise ValueError(f"transaction outside an attempt block: {line[:60]}")
            p = line.split(",")
            rows.append((attempt, pattern, p[0], int(p[1]), p[2], int(p[3]), p[4], float(p[7])))
    df = pd.DataFrame(rows, columns=["attempt_id", "pattern", "time", "from_bank", "src", "to_bank", "dst", "paid"])
    df["minute"] = pd.to_datetime(df.pop("time"), format="%Y/%m/%d %H:%M").to_numpy("datetime64[m]").astype(np.int64)
    df["cents"] = np.round(df.pop("paid") * 100).astype(np.int64)
    return df


class LabelSource:
    def __init__(self, store: PointInTimeStore, pattern_file: Optional[Path] = None):
        self.store = store
        self.attempt = np.full(store.n, -1, np.int32)
        self.pattern: dict[int, str] = {}
        self.match_report: dict[str, int] = {}
        if pattern_file is not None and Path(pattern_file).exists():
            self._match(parse_pattern_file(Path(pattern_file)))

    def _match(self, pat: pd.DataFrame) -> None:
        s = self.store
        laundering = np.flatnonzero(s.labels_for(range(s.n)) == 1)
        ours = pd.DataFrame({
            "row": laundering, "minute": s.minute[laundering],
            "from_bank": s.from_bank[laundering], "src": s.accounts[s.src[laundering]],
            "to_bank": s.to_bank[laundering], "dst": s.accounts[s.dst[laundering]],
            "cents": np.round(s.amount_paid[laundering] * 100).astype(np.int64),
        })
        key = ["minute", "from_bank", "src", "to_bank", "dst", "cents"]
        merged = ours.merge(pat, on=key, how="inner")
        # a row listed in two attempts keeps the first; counted in the report
        merged = merged.sort_values(["row", "attempt_id"])
        dup = int(merged.duplicated("row").sum())
        merged = merged.drop_duplicates("row")
        self.attempt[merged["row"].to_numpy()] = merged["attempt_id"].to_numpy(np.int32)
        self.pattern = dict(zip(pat["attempt_id"], pat["pattern"]))
        in_window = (pat["minute"] >= s.minute[0]) & (pat["minute"] <= s.minute[-1])
        self.match_report = {
            "laundering_rows": len(laundering),
            "matched_rows": len(merged),
            "undocumented_rows": len(laundering) - len(merged),
            "pattern_rows_in_window": int(in_window.sum()),
            "pattern_rows_in_window_unmatched": int(in_window.sum()) - len(merged) - dup,
            "rows_in_two_attempts": dup,
            "attempts_touching_window": int(merged["attempt_id"].nunique()),
        }

    def labels(self, case_id: str, global_row: int, group: Optional[str] = None) -> CaseLabels:
        r = int(global_row)
        is_l = bool(self.store.labels_for([r])[0])
        a = int(self.attempt[r])
        return CaseLabels(case_id=case_id, is_laundering=is_l,
                          pattern=self.pattern.get(a) if a >= 0 else None,
                          attempt_id=str(a) if a >= 0 else None, group=group)

    def pattern_counts(self, rows) -> Counter:
        return Counter(self.pattern.get(int(self.attempt[r]), "UNDOCUMENTED" if self.store.labels_for([r])[0]
                                        else "LEGITIMATE") for r in rows)
