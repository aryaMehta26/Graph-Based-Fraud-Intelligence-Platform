"""Transactions of every account named in a v3 case, for the dashboard's account view.

An analyst who clicks an account in a case needs its history at the time of the alert. Loading all
31 M transactions into the dashboard is too heavy, so this keeps only the accounts that appear in
the built cases (alert accounts and every account in their evidence), with their transactions up to
the latest alert they appear in. The dashboard then filters to "strictly before this alert's time".
The label column is dropped: nothing here can reveal ground truth.

    python scripts/v3/build_case_accounts.py            # -> artifacts/v3/case_accounts.parquet
Needs experiments/clean_split/data/processed/split_{train,val,test}.parquet (Drive v3_pipeline_inputs).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
ACCOUNT = re.compile(r"^[0-9A-F]{9}$")
COLUMNS = ["Timestamp", "From Bank", "src_acct", "To Bank", "dst_acct", "Amount Paid", "Payment Currency",
           "Amount Received", "Receiving Currency", "Payment Format"]


def _accounts(value, out: set) -> None:
    if isinstance(value, str):
        if ACCOUNT.match(value):
            out.add(value)
    elif isinstance(value, dict):
        for v in value.values():
            _accounts(v, out)
    elif isinstance(value, list):
        for v in value:
            _accounts(v, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=ROOT / "artifacts" / "v3" / "cases")
    ap.add_argument("--splits", type=Path, default=ROOT / "experiments" / "clean_split" / "data" / "processed")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "v3" / "case_accounts.parquet")
    args = ap.parse_args()

    latest: dict[str, str] = {}
    for name in ("val_cases.jsonl", "test_cases.jsonl"):
        for line in open(args.cases / name):
            d = json.loads(line)
            found: set = set()
            _accounts(d["alert"], found)
            _accounts([e["data"] for e in d["evidence"]], found)
            for a in found:
                latest[a] = max(latest.get(a, ""), d["as_of"])
    print(f"{len(latest):,} accounts named in cases")
    wanted = pa.array(sorted(latest))
    parts = []
    for split in ("train", "val", "test"):
        f = pq.ParquetFile(args.splits / f"split_{split}.parquet")
        for i in range(f.num_row_groups):
            t = f.read_row_group(i, columns=COLUMNS)
            src, dst = t.column("src_acct").cast(pa.string()), t.column("dst_acct").cast(pa.string())
            mask = pc.or_(pc.is_in(src, value_set=wanted), pc.is_in(dst, value_set=wanted))
            if pc.any(mask).as_py():
                parts.append(t.filter(mask).to_pandas())
    df = pd.concat(parts, ignore_index=True)
    df["src_acct"], df["dst_acct"] = df["src_acct"].astype(str), df["dst_acct"].astype(str)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    # keep a row only up to the latest alert time of the case account(s) it belongs to
    limit = pd.to_datetime(pd.Series(latest))
    cap = pd.concat([df["src_acct"].map(limit), df["dst_acct"].map(limit)], axis=1).max(axis=1)
    df = df[df["Timestamp"] < cap].sort_values("Timestamp").reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"{len(df):,} transactions -> {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
