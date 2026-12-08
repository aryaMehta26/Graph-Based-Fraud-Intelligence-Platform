"""Fit the score-only control (two detector-score cut-offs) on the SFT training rows.

The cut-offs are chosen to reproduce the SFT target verdicts as well as the score alone can, using
only the training period (sft_split == train), and are written to data/v3/score_baseline.json.
evaluate.py --investigator score-only then applies them to dev/test cases.

    python scripts/v3/fit_score_baseline.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.aml.v3.evaluation import fit_score_thresholds  # noqa: E402


def main() -> int:
    sft = ROOT / "artifacts" / "v3" / "sft"
    targets = [json.loads(l) for l in open(sft / "targets.jsonl")]
    train = [t for t in targets if t["sft_split"] == "train"]
    low, high, acc = fit_score_thresholds([t["oof_score"] for t in train], [t["target_verdict"] for t in train])
    val = [t for t in targets if t["sft_split"] == "val"]
    pred = lambda s: "SUPPORTED" if s >= high else "NOT_SUPPORTED" if s < low else "INSUFFICIENT_EVIDENCE"
    val_acc = sum(pred(t["oof_score"]) == t["target_verdict"] for t in val) / len(val)
    out = {"low": low, "high": high, "fitted_on": "SFT train rows (out-of-fold M4 scores)", "n": len(train),
           "target_agreement_train": round(acc, 4), "target_agreement_sft_val": round(val_acc, 4),
           "sft_manifest": json.loads((sft / "manifest.json").read_text()).get("created_at")}
    path = ROOT / "data" / "v3" / "score_baseline.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
