"""Point-in-time transaction store for case building (#38).

Holds every transaction of the clean chronological split (train, val, test, Sep 1-16) in time
order and answers "what had this account done before minute t". All queries are strictly
before the given minute, the same rule the M4 features use (build_pattern_features.py), so a
case never contains its own alert, a same-minute payment or anything later.

Ground-truth labels are kept in a private array that only ``labels_for`` reads; the case
builder never calls it. Transaction ids are ``T<global row>`` over train + val + test in
file order, so they are stable for a given set of split files (see ``manifest``).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

SPLIT_ORDER = ("train", "val", "test")
RAW_COLUMNS = ["Timestamp", "From Bank", "src_acct", "To Bank", "dst_acct", "Amount Received",
               "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering"]
DAY = 24 * 60
WEEK = 7 * DAY
EPOCH = datetime(1970, 1, 1)


def to_minute(value: Any) -> int:
    """Minutes since 1970 for an ISO string, datetime or pandas Timestamp."""
    if isinstance(value, (int, np.integer)):
        return int(value)
    ts = pd.Timestamp(value)
    return int(ts.value // 60_000_000_000)


def to_iso(minute: int) -> str:
    return (EPOCH + timedelta(minutes=int(minute))).isoformat(timespec="minutes") + ":00"


def default_split_dir(root: Path) -> Path:
    return Path(root) / "experiments" / "clean_split" / "data" / "processed"


def file_sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return "sha256:" + h.hexdigest()


@dataclass
class AccountView:
    """One account's activity strictly before a cutoff minute."""
    account: str
    before: int
    sent: np.ndarray       # global rows, time order
    received: np.ndarray   # global rows, time order


class PointInTimeStore:
    def __init__(self, frame: pd.DataFrame, split_sizes: Optional[dict[str, int]] = None,
                 manifest: Optional[dict[str, Any]] = None):
        if not frame["Timestamp"].is_monotonic_increasing:
            raise ValueError("transactions must be in time order")
        n = len(frame)
        self.n = n
        self.split_sizes = dict(split_sizes or {"all": n})
        self.split_offsets, start = {}, 0
        for name, size in self.split_sizes.items():
            self.split_offsets[name] = start
            start += size
        if start != n:
            raise ValueError("split sizes do not add up to the number of rows")
        self.manifest = manifest or {}

        self.minute = (frame["Timestamp"].to_numpy("datetime64[m]").astype(np.int64)).astype(np.int64)
        codes, self.accounts = pd.factorize(pd.concat([frame["src_acct"], frame["dst_acct"]], ignore_index=True))
        self.src = codes[:n].astype(np.int32)
        self.dst = codes[n:].astype(np.int32)
        self._account_index = pd.Index(self.accounts)
        self.from_bank = frame["From Bank"].to_numpy(np.int64)
        self.to_bank = frame["To Bank"].to_numpy(np.int64)
        self.amount_paid = frame["Amount Paid"].to_numpy(np.float64)
        self.amount_received = frame["Amount Received"].to_numpy(np.float64)
        cur_codes, self.currencies = pd.factorize(
            pd.concat([frame["Payment Currency"], frame["Receiving Currency"]], ignore_index=True))
        self.pay_cur = cur_codes[:n].astype(np.int16)
        self.recv_cur = cur_codes[n:].astype(np.int16)
        fmt_codes, self.formats = pd.factorize(frame["Payment Format"])
        self.fmt = fmt_codes.astype(np.int16)
        self.__labels = frame["Is Laundering"].to_numpy(np.int8) if "Is Laundering" in frame else None

        n_acc = len(self.accounts)
        self.out_order, self.out_ptr = self._csr(self.src, n_acc)
        self.in_order, self.in_ptr = self._csr(self.dst, n_acc)
        self.out_t = self.minute[self.out_order]
        self.in_t = self.minute[self.in_order]

    # ------------------------------------------------------------------ build
    @staticmethod
    def _csr(keys: np.ndarray, n_keys: int) -> tuple[np.ndarray, np.ndarray]:
        order = np.argsort(keys, kind="stable")  # rows are time-sorted, so each key's rows stay time-sorted
        ptr = np.zeros(n_keys + 1, np.int64)
        np.cumsum(np.bincount(keys, minlength=n_keys), out=ptr[1:])
        return order.astype(np.int64), ptr

    @classmethod
    def from_splits(cls, split_dir: Path, splits: Sequence[str] = SPLIT_ORDER, hash_files: bool = True):
        split_dir = Path(split_dir)
        frames, sizes, files = [], {}, {}
        for name in splits:
            path = split_dir / f"split_{name}.parquet"
            df = pd.read_parquet(path, columns=RAW_COLUMNS)
            frames.append(df)
            sizes[name] = len(df)
            files[name] = {"path": str(path), "rows": len(df),
                           "sha256": file_sha256(path) if hash_files else None}
        frame = pd.concat(frames, ignore_index=True)
        del frames
        return cls(frame, sizes, {"splits": files, "rule": "strictly before the alert minute"})

    # ------------------------------------------------------------------ ids
    def global_row(self, split: str, row: int) -> int:
        if not 0 <= row < self.split_sizes[split]:
            raise IndexError(f"row {row} outside split {split}")
        return self.split_offsets[split] + int(row)

    def split_of(self, global_row: int) -> str:
        for name in self.split_sizes:
            off = self.split_offsets[name]
            if off <= global_row < off + self.split_sizes[name]:
                return name
        raise IndexError(global_row)

    @staticmethod
    def tx_id(global_row: int) -> str:
        return f"T{int(global_row)}"

    @staticmethod
    def row_of(tx_id: str) -> int:
        if not (isinstance(tx_id, str) and tx_id.startswith("T") and tx_id[1:].isdigit()):
            raise KeyError(tx_id)
        return int(tx_id[1:])

    def account_code(self, account: str) -> int:
        return int(self._account_index.get_loc(account))

    # ------------------------------------------------------------------ queries
    def _window(self, order, ptr, times, code, before, since):
        lo, hi = ptr[code], ptr[code + 1]
        seg = times[lo:hi]
        e = lo + np.searchsorted(seg, before, side="left")      # strictly before `before`
        s = lo if since is None else lo + np.searchsorted(seg, since, side="left")
        return order[s:e]

    def sent_before(self, code: int, before: int, since: Optional[int] = None) -> np.ndarray:
        return self._window(self.out_order, self.out_ptr, self.out_t, code, before, since)

    def received_before(self, code: int, before: int, since: Optional[int] = None) -> np.ndarray:
        return self._window(self.in_order, self.in_ptr, self.in_t, code, before, since)

    def view(self, account: str | int, before: int) -> AccountView:
        code = account if isinstance(account, (int, np.integer)) else self.account_code(account)
        return AccountView(str(self.accounts[code]), int(before),
                           self.sent_before(code, before), self.received_before(code, before))

    def transaction(self, global_row: int) -> dict[str, Any]:
        """Display fields of one transaction. Never includes the label."""
        r = int(global_row)
        return {
            "tx_id": self.tx_id(r),
            "time": to_iso(self.minute[r]),
            "from_bank": int(self.from_bank[r]),
            "from_account": str(self.accounts[self.src[r]]),
            "to_bank": int(self.to_bank[r]),
            "to_account": str(self.accounts[self.dst[r]]),
            "amount_paid": round(float(self.amount_paid[r]), 2),
            "payment_currency": str(self.currencies[self.pay_cur[r]]),
            "amount_received": round(float(self.amount_received[r]), 2),
            "receiving_currency": str(self.currencies[self.recv_cur[r]]),
            "payment_format": str(self.formats[self.fmt[r]]),
        }

    # ------------------------------------------------------------------ labels (evaluator only)
    def labels_for(self, rows: Iterable[int]) -> np.ndarray:
        if self.__labels is None:
            raise ValueError("store was built without labels")
        if isinstance(rows, range):
            return self.__labels[rows.start:rows.stop:rows.step]
        return self.__labels[np.asarray(rows if isinstance(rows, np.ndarray) else list(rows), dtype=np.int64)]

    @property
    def first_minute(self) -> int:
        return int(self.minute[0])
