"""Evaluate an investigator on built cases and record the run (#47).

    python scripts/v3/evaluate.py --investigator rules --split val
    python scripts/v3/evaluate.py --investigator stub-rules-json --corrupt-first 0.2 --split val --sample 500
    python scripts/v3/evaluate.py --investigator stub-always-supported --split val --mlflow

Investigators: rules (variant A), stub-always-supported (the old Gemma behaviour),
stub-rules-json (a fake model answering with the rules' JSON; exercises parsing and retry),
backend (a v3 model backend from src/aml/v3/backends.py, e.g. --backend stub,
--backend openai:http://localhost:8000/v1,model=aml or --backend modal:<url>).

Writes (gitignored):
  artifacts/v3/reports/{name}.jsonl       every verified report
  artifacts/v3/results/{results file}     ResultsFile with one RunResult per run name
With --mlflow, logs params, metrics with CIs and both files to MLflow (MLFLOW_TRACKING_URI,
or a local SQLite store under artifacts/v3/mlflow/).

The test split is frozen until the single final run (#50) and needs --final-test-run.
"""
import argparse
import json
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.aml.v3.evaluation import (ModelInvestigator, RulesInvestigator, RunConfig, ScoreOnlyInvestigator,  # noqa: E402
                                   always_supported_stub,
                                   case_ids_sha256, compute_metrics, file_sha256, git_commit, log_mlflow,
                                   rules_json_stub, run, run_result)
from src.aml.v3.schemas import CaseV3, ResultsFile  # noqa: E402

SHOW = ["laundering_kept_supported", "laundering_dismissed_not_supported", "false_positives_cleared",
        "false_positives_left_supported", "precision_supported", "f1_supported", "balanced_accuracy",
        "abstention_rate", "pattern_accuracy_when_supported", "pattern_macro_f1", "visible_pattern_accuracy", "target_verdict_accuracy",
        "citation_validity", "failed_verification_rate", "first_attempt_pass_rate", "retry_rate",
        "unparsable_output_rate", "analyst_review_rate", "latency_p50_s", "latency_p90_s"]


def make_investigator(args):
    if args.investigator == "rules":
        return RulesInvestigator()
    if args.investigator == "score-only":
        fit = json.loads((ROOT / "data" / "v3" / "score_baseline.json").read_text())
        return ScoreOnlyInvestigator(fit["low"], fit["high"])
    if args.investigator == "stub-always-supported":
        return ModelInvestigator("stub-always-supported", always_supported_stub, backend="stub", model="stub")
    if args.investigator == "backend":
        from src.aml.v3.backends import make_backend
        backend = make_backend(args.backend)
        hide = tuple(h for h in (args.hide or "").replace("+", ",").split(",") if h)
        name = (args.name_prefix or backend.name) + (f"-hide-{'-'.join(hide)}" if hide else "")
        return ModelInvestigator(name, backend.generate, model=backend.info.model, backend=backend.info.name, hide=hide)
    if args.investigator == "stub-rules-json":
        return ModelInvestigator("stub-rules-json", rules_json_stub(args.corrupt_first, args.seed), backend="stub",
                                 model="stub")
    raise SystemExit(f"unknown investigator {args.investigator}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--investigator", default="rules",
                    choices=["rules", "score-only", "stub-always-supported", "stub-rules-json", "backend"])
    ap.add_argument("--backend", default="stub",
                    help="with --investigator backend: stub | transformers:<model>[@rev][,adapter=<dir>] | "
                         "openai:<base_url>,model=<name> | modal:<url>")
    ap.add_argument("--hide", default="", help="with --investigator backend: leave detector fields out of the prompt: "
                                                 "score | reasons | score+reasons (shortcut test / ablation)")
    ap.add_argument("--name-prefix", help="investigator name for backend runs (default: the backend kind)")
    ap.add_argument("--set", dest="eval_set", choices=["dev", "dev_mini", "test"],
                    help="evaluation set from data/v3/eval_sets/ (hash-checked); overrides --split")
    ap.add_argument("--split", default="val")
    ap.add_argument("--sample", type=int, help="evaluate a fixed-seed random sample of cases")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", help="run name (default: investigator_split[_nSAMPLE])")
    ap.add_argument("--variant", help="ablation variant A-E this run represents")
    ap.add_argument("--corrupt-first", type=float, default=0.0, help="stub-rules-json: share of first answers corrupted")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=1, help="cases sent concurrently (use ~16-32 against a vLLM server)")
    ap.add_argument("--cases", type=Path, default=ROOT / "artifacts" / "v3" / "cases")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "v3")
    ap.add_argument("--results", default="dev_runs.json", help="results file name under artifacts/v3/results/")
    ap.add_argument("--mlflow", action="store_true")
    ap.add_argument("--final-test-run", action="store_true")
    args = ap.parse_args()
    set_manifest = None
    if args.eval_set:
        from src.aml.v3.eval_sets import load_set
        set_manifest, cases, labels = load_set(ROOT / "data" / "v3" / "eval_sets" / f"{args.eval_set}.json", args.cases)
        args.split = set_manifest["split"]
    if (args.split == "test" or (set_manifest or {}).get("frozen")) and not args.final_test_run:
        raise SystemExit("the test split is frozen until the final run (#50); pass --final-test-run only then")

    inv = make_investigator(args)
    label = args.eval_set or args.split
    name = args.name or f"{inv.name}_{label}" + (f"_n{args.sample}" if args.sample else "")
    variant = args.variant or getattr(inv, "variant", None)
    cases_path = args.cases / f"{args.split}_cases.jsonl"
    if set_manifest is None:
        cases = [CaseV3.from_dict(json.loads(l)) for l in open(cases_path)]
        labels = {json.loads(l)["case_id"]: json.loads(l) for l in open(args.cases / f"{args.split}_labels.jsonl")}
        if args.sample and args.sample < len(cases):
            cases = sorted(random.Random(args.seed).sample(cases, args.sample), key=lambda c: c.case_id)
        manifest = case_ids_sha256(sorted(c.case_id for c in cases))
    else:
        manifest = set_manifest["hashes"]["case_content"]

    # rubric targets (the same rubric as the SFT answers) for target-verdict and visible-pattern accuracy
    from src.aml.v3.targets import eval_targets
    for c in cases:
        lab = labels[c.case_id]
        labels[c.case_id] = {**lab, **eval_targets(c, bool(lab["is_laundering"]), lab.get("pattern"))}

    t0 = time.time()
    results = run(inv, cases, labels, workers=args.workers)
    metrics = compute_metrics(results, n_boot=args.n_boot, seed=args.seed)
    cfg = RunConfig(name=name, split=args.split, variant=variant, investigator=inv.name, model=inv.model,
                    backend=inv.backend, sample=args.sample, seed=args.seed, n_boot=args.n_boot,
                    extra={"cases_file_sha256": file_sha256(cases_path), "corrupt_first": args.corrupt_first, "workers": args.workers,
                           "hidden_from_model": args.hide or "none",
                           "eval_set": args.eval_set or ""})
    result = run_result(cfg, results, metrics, manifest, git_commit(ROOT))

    (args.out / "reports").mkdir(parents=True, exist_ok=True)
    (args.out / "results").mkdir(parents=True, exist_ok=True)
    reports_path = args.out / "reports" / f"{name}.jsonl"
    with open(reports_path, "w") as f:
        for r in results:
            f.write(json.dumps({"case_id": r.case_id, "latency_s": round(r.latency_s, 4), "attempts": r.attempts,
                                "report": r.report.to_dict()}, separators=(",", ":")) + "\n")
    results_path = args.out / "results" / args.results
    rf = ResultsFile.from_json(results_path.read_text()) if results_path.exists() else \
        ResultsFile(created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                    notes="Frozen test set: the single final run (#50). Plan locked in data/v3/final_test_plan.json."
                    if args.final_test_run else "Development runs (val/train). Not the frozen test results.")
    rf.runs = [x for x in rf.runs if x.name != name] + [result]
    if args.mlflow:
        uri = os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{(args.out / 'mlflow' / 'mlflow.db').resolve()}"
        (args.out / "mlflow").mkdir(parents=True, exist_ok=True)
        result.mlflow_run_id = log_mlflow(cfg, result, [reports_path], uri)
    errors = rf.validate()
    if errors:
        raise SystemExit(f"results file invalid: {errors}")
    results_path.write_text(rf.to_json())

    n_l = int(metrics["confusion_laundering_SUPPORTED"].n)
    n_g = int(metrics["confusion_legitimate_SUPPORTED"].n)
    print(f"{name}: {len(results):,} cases ({n_l:,} laundering, {n_g:,} legitimate) in {time.time() - t0:.1f}s"
          + (f"  mlflow run {result.mlflow_run_id}" if result.mlflow_run_id else ""))
    print(f"{'confusion':12} {'SUPPORTED':>10} {'NOT_SUPP.':>10} {'INSUFF.':>10}")
    for g in ("laundering", "legitimate"):
        print(f"{g:12} " + " ".join(f"{int(metrics[f'confusion_{g}_{v}'].value):>10,}"
                                    for v in ("SUPPORTED", "NOT_SUPPORTED", "INSUFFICIENT_EVIDENCE")))
    for k in SHOW:
        if k in metrics:
            m = metrics[k]
            print(f"  {k:36} {m.value:8.3f}  [{m.ci_low:.3f}, {m.ci_high:.3f}]  n={m.n}")
    print(f"-> {reports_path.relative_to(args.out.parent.parent) if reports_path.is_relative_to(args.out.parent.parent) else reports_path}"
          f", {results_path.name} ({len(rf.runs)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
