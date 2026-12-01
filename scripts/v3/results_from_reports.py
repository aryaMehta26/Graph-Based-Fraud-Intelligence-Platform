"""Recompute a results-file entry from a saved reports file, with the same metric code as evaluate.py.

No model is called: the verdicts are read from the reports. Used when several evaluation containers wrote
the same results file at once and only the last write survived (the per-case report files are separate).

    python scripts/v3/results_from_reports.py --set test --reports <dir>/llama31-8b-v3-dropout_test.jsonl \
        --results <dir>/final_v3.json --model meta-llama/Llama-3.1-8B-Instruct --backend openai --final-test-run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.aml.v3.eval_sets import load_set  # noqa: E402
from src.aml.v3.evaluation import CaseResult, compute_metrics, run_result, RunConfig  # noqa: E402
from src.aml.v3.schemas import ReportV3, ResultsFile  # noqa: E402
from src.aml.v3.targets import eval_targets  # noqa: E402


def results_from_reports(eval_set: str, reports: Path, cases_dir: Path) -> tuple[list[CaseResult], dict]:
    manifest, cases, labels = load_set(ROOT / "data" / "v3" / "eval_sets" / f"{eval_set}.json", cases_dir)
    saved = {(d := json.loads(line))["case_id"]: d for line in open(reports)}
    missing = [c.case_id for c in cases if c.case_id not in saved]
    if missing or len(saved) != len(cases):
        raise SystemExit(f"{reports.name}: {len(saved)} reports for {len(cases)} cases, {len(missing)} missing")
    out = []
    for c in cases:  # same order as evaluate.py, so the bootstrap draws the same resamples
        lab = {**labels[c.case_id], **eval_targets(c, bool(labels[c.case_id]["is_laundering"]), labels[c.case_id].get("pattern"))}
        d = saved[c.case_id]
        out.append(CaseResult(c.case_id, bool(lab["is_laundering"]), lab.get("pattern"), lab.get("target_verdict"),
                              ReportV3.from_dict(d["report"]), d["attempts"], d["latency_s"], lab.get("target_pattern")))
    return out, manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="eval_set", required=True)
    ap.add_argument("--reports", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--cases", type=Path, default=ROOT / "artifacts" / "v3" / "cases")
    ap.add_argument("--model", default=None)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--final-test-run", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the metrics, do not write the results file")
    args = ap.parse_args()
    manifest = json.loads((ROOT / "data" / "v3" / "eval_sets" / f"{args.eval_set}.json").read_text())
    if manifest.get("frozen") and not args.final_test_run:
        raise SystemExit("frozen set: pass --final-test-run")
    results, manifest = results_from_reports(args.eval_set, args.reports, args.cases)
    name = args.reports.stem
    metrics = compute_metrics(results, n_boot=args.n_boot, seed=args.seed)
    cfg = RunConfig(name=name, split=manifest["split"], variant=None, investigator="backend", model=args.model,
                    backend=args.backend, n_boot=args.n_boot, seed=args.seed)
    result = run_result(cfg, results, metrics, manifest["hashes"]["case_content"], None)
    if args.dry_run:
        print(json.dumps(result.to_dict()["metrics"] if hasattr(result, "to_dict") else {k: m.value for k, m in metrics.items()}))
        return
    rf = ResultsFile.from_json(args.results.read_text()) if args.results.exists() else ResultsFile(
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S"), notes="")
    rf.runs = [x for x in rf.runs if x.name != name] + [result]
    errors = rf.validate()
    if errors:
        raise SystemExit(f"results file invalid: {errors}")
    args.results.write_text(rf.to_json())
    print(f"{name}: rebuilt from {len(results)} reports -> {args.results}")


if __name__ == "__main__":
    main()
