"""Score-dropout variant of the SFT v3 set (#48/#50): teach the model to work with and without the
detector's score, so it cannot lean on the score alone.

Same 2,400 cases, same split and same target answers as build_sft.py. Each case is assigned
deterministically (sha256 of the case id) to one input view:
  full (50%) | score hidden (25%) | score and SHAP reasons hidden (25%)
using the same hide_from_model() as evaluation. When the score is hidden the target risk level
CRITICAL (which is read from the calibrated probability) becomes HIGH; nothing else changes.

    python scripts/v3/build_sft_dropout.py      # -> artifacts/v3/sft/sft_{train,val}_dropout.jsonl
"""
from __future__ import annotations

import collections
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.aml.v3.evaluation import file_sha256, hide_from_model  # noqa: E402
from src.aml.v3.prompt import sft_example  # noqa: E402
from src.aml.v3.schemas import CaseV3  # noqa: E402

VIEWS = ((), (), ("score",), ("score", "reasons"))


def view_for(case_id: str) -> tuple:
    return VIEWS[int(hashlib.sha256(case_id.encode()).hexdigest(), 16) % len(VIEWS)]


def main() -> int:
    sft = ROOT / "artifacts" / "v3" / "sft"
    cases = {(c := CaseV3.from_dict(json.loads(l))).case_id: c for l in open(sft / "cases.jsonl")}
    counts = collections.Counter()
    for split in ("train", "val"):
        with open(sft / f"sft_{split}.jsonl") as fin, open(sft / f"sft_{split}_dropout.jsonl", "w") as fout:
            for line in fin:
                row = json.loads(line)
                answer = json.loads(row["messages"][-1]["content"])
                hide = view_for(row["case_id"])
                if "score" in hide and answer["assessment"]["risk_level"] == "CRITICAL":
                    answer["assessment"]["risk_level"] = "HIGH"
                out = sft_example(hide_from_model(cases[row["case_id"]], hide), answer)
                out = {"case_id": row["case_id"], **out, "hidden_from_model": list(hide)}
                fout.write(json.dumps(out) + "\n")
                counts[(split, "+".join(hide) or "full")] += 1
    manifest = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": "sft_train.jsonl / sft_val.jsonl",
                "views": {f"{s}/{v}": n for (s, v), n in sorted(counts.items())},
                "rule": "sha256(case_id) % 4: 0,1 full; 2 score hidden; 3 score+reasons hidden; CRITICAL->HIGH when score hidden",
                "hashes": {n: file_sha256(sft / n) for n in ("sft_train_dropout.jsonl", "sft_val_dropout.jsonl")}}
    (sft / "manifest_dropout.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest["views"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
