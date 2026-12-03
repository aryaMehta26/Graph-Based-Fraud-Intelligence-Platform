"""Point-in-time account profiles for the case workflow ("who is this account?").

Reads artifacts/v3/case_accounts.parquet (scripts/v3/build_case_accounts.py): transactions of every
account named in a case, no labels. A profile only uses transactions strictly before the alert time,
the same rule as the case builder, so nothing from the future leaks into what the analyst sees.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Optional

import pandas as pd

_lock = threading.Lock()
# The two history files have different column sets (case_accounts.parquet keeps bank ids and
# received amounts; the live history bundle does not), so rows are always read by name.
_TX = ["Timestamp", "src_acct", "dst_acct", "Amount Paid", "Payment Currency", "Payment Format"]


class AccountStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._df: Optional[pd.DataFrame] = None
        self._idx: dict[str, Any] = {}

    def available(self) -> bool:
        return self.path.exists()

    def _load(self) -> None:
        with _lock:
            if self._df is not None:
                return
            df = pd.read_parquet(self.path)
            df["Timestamp"] = pd.to_datetime(df["Timestamp"])
            idx: dict[str, list] = {}
            for col in ("src_acct", "dst_acct"):
                for acc, rows in df.groupby(col).indices.items():
                    idx.setdefault(acc, []).append(rows)
            import numpy as np
            self._idx = {a: np.unique(np.concatenate(r)) for a, r in idx.items()}
            self._df = df

    def inflows(self, account: str, as_of: str, currency: str, top: int = 3) -> dict[str, Any]:
        """Money the account received before the alert, in one currency: total and largest payments."""
        self._load()
        rows = self._idx.get(account)
        if rows is None:
            return {"total": 0.0, "count": 0, "largest": []}
        t = self._df.iloc[rows]
        t = t[(t["Timestamp"] < pd.Timestamp(as_of)) & (t["dst_acct"] == account) & (t["src_acct"] != account)
              & (t["Payment Currency"] == currency)]
        big = t.nlargest(top, "Amount Paid")
        return {"total": round(float(t["Amount Paid"].sum()), 2), "count": int(len(t)),
                "largest": [{"from": src, "amount": round(float(amount), 2), "time": ts.isoformat()}
                            for ts, src, _, amount, _, _ in big[_TX].itertuples(index=False, name=None)]}

    def profile(self, account: str, as_of: str, case_accounts: Optional[dict[str, str]] = None, recent: int = 40) -> dict[str, Any]:
        self._load()
        cut = pd.Timestamp(as_of)
        rows = self._idx.get(account)
        if rows is None:
            return {"account": account, "found": False}
        t = self._df.iloc[rows]
        t = t[t["Timestamp"] < cut]
        sent, got = t[t["src_acct"] == account], t[t["dst_acct"] == account]

        def side(x: pd.DataFrame, other: str) -> dict[str, Any]:
            if x.empty:
                return {"total": 0}
            last7 = x[x["Timestamp"] >= cut - pd.Timedelta(days=7)]
            cur = x["Payment Currency"].mode().iat[0]
            same = x[x["Payment Currency"] == cur]["Amount Paid"]
            return {"total": int(len(x)), "last_7d": int(len(last7)),
                    "last_24h": int((x["Timestamp"] >= cut - pd.Timedelta(days=1)).sum()),
                    "counterparties": int(x[other].nunique()), "counterparties_7d": int(last7[other].nunique()),
                    "main_currency": cur, "median_amount": round(float(same.median()), 2), "largest_amount": round(float(same.max()), 2),
                    "formats": {k: int(v) for k, v in x["Payment Format"].value_counts().head(4).items()},
                    "last_time": x["Timestamp"].max().isoformat()}

        ca = case_accounts or {}
        tx = []
        for r in t.tail(recent).iloc[::-1][_TX].itertuples(index=False, name=None):
            timestamp, src_acct, dst_acct, amount_paid, currency, payment_format = r
            out = src_acct == account
            cp = dst_acct if out else src_acct
            tx.append({"time": timestamp.isoformat(), "direction": "sent" if out else "received", "counterparty": cp,
                       "amount": round(float(amount_paid), 2), "currency": currency,
                       "format": payment_format, "in_case": ca.get(cp)})
        links = sorted({x["counterparty"] for x in tx if x["in_case"]})
        return {"account": account, "found": True, "as_of": as_of,
                "first_seen": t["Timestamp"].min().isoformat() if len(t) else None,
                "transactions_before_alert": int(len(t)), "sent": side(sent, "dst_acct"), "received": side(got, "src_acct"),
                "recent": tx, "linked_case_accounts": links,
                "note": "Transactions strictly before the alert time, from Sep 1 (start of the data). No labels."}
