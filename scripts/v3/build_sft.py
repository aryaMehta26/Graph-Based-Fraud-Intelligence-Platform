"""Build the SFT v3 training set from realistic training-period alerts (#43).

1. Candidates: training rows whose out-of-fold M4 score (#39, folds >= 2) is at or above the review
   threshold: realistic alerts from Sep 4 to Sep 12, laundering and legitimate look-alikes.
2. Cases: built point in time like every other case (#38, #41), but the detector score and
   why-flagged SHAP come from the row's own out-of-fold model, not the in-sample deployed booster,
   so the model never learns "score 0.99 means laundering" from overconfident training scores.
3. Targets: the evidence rubric (src/aml/v3/targets.py). Every target is verified like a model
   answer and must have 0 hard failures (all citations resolve, all numbers grounded).
4. Selection: laundering alerts spread across the IBM patterns, plus legitimate look-alikes.
5. Split: the last ~10% of alerts by time are held out as sft_val.

Writes artifacts/v3/sft/ (gitignored): sft_train.jsonl and sft_val.jsonl (chat rows: system, user,
assistant), cases.jsonl, targets.jsonl (evaluator view: label, pattern, target verdict, reason) and
manifest.json; the manifest (counts and hashes only) is also written to data/v3/sft/manifest.json.

    python scripts/v3/build_sft.py [--root REPO] [--laundering 1400] [--legitimate 1000]
"""
import argparse
import collections
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.aml.typologies import load_typology_knowledge  # noqa: E402
from src.aml.v3.case_builder import BuilderConfig, CaseBuilder, audit_case, estimate_tokens  # noqa: E402
from src.aml.v3.features import load_features  # noqa: E402
from src.aml.v3.history import PointInTimeStore, default_split_dir, file_sha256, to_iso  # noqa: E402
from src.aml.v3.labels import DEFAULT_PATTERN_FILE, LabelSource  # noqa: E402
from src.aml.v3.prompt import PROMPT_VERSION, sft_example  # noqa: E402
from src.aml.v3.retrieval import RetrievalConfig, Retriever  # noqa: E402
from src.aml.v3.schemas import IBM_PATTERNS, ReportV3  # noqa: E402
from src.aml.v3.targets import RUBRIC_VERSION, target_output  # noqa: E402
from src.aml.v3.verifier import verify  # noqa: E402
from src.aml.v3.why_flagged import WhyFlaggedExplainer  # noqa: E402

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def select(rows, is_l, pattern, n_l, n_g, rng):
    """Laundering spread as evenly as possible over patterns (undocumented kept as they come), then
    legitimate look-alikes at random."""
    by_p = collections.defaultdict(list)
    for r in rows:
        if is_l[r]:
            by_p[pattern[r] or "UNDOCUMENTED"].append(r)
    for v in by_p.values():
        rng.shuffle(v)
    chosen, quota, left = [], {}, n_l
    groups = sorted(by_p, key=lambda p: len(by_p[p]))
    for i, p in enumerate(groups):          # smallest groups first; the rest share what remains
        quota[p] = min(len(by_p[p]), left // (len(groups) - i))
        left -= quota[p]
        chosen += by_p[p][: quota[p]]
    legit = [r for r in rows if not is_l[r]]
    rng.shuffle(legit)
    return sorted(chosen), sorted(legit[:n_g]), quota


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--laundering", type=int, default=1400)
    ap.add_argument("--legitimate", type=int, default=1000)
    ap.add_argument("--val-share", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--oof", type=Path, default=ROOT / "artifacts" / "v3" / "oof")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "v3" / "sft")
    ap.add_argument("--patterns", type=Path, default=DEFAULT_PATTERN_FILE)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    import xgboost as xgb

    oof_manifest = json.loads((args.oof / "train_oof_manifest.json").read_text())
    oof = np.load(args.oof / "train_oof_scores.npy")
    threshold = oof_manifest["review_threshold"]
    store = PointInTimeStore.from_splits(default_split_dir(args.root))
    labels = LabelSource(store, args.patterns)
    log(f"store {store.n:,} rows; patterns matched {labels.match_report.get('matched_rows', 0):,}")

    fold_of = np.zeros(len(oof), np.int8)
    for f in oof_manifest["per_fold"]:
        fold_of[f["score_rows"][0]:f["score_rows"][1]] = f["fold"]
    min_fold = oof_manifest["overall"]["usable_for_selection"]["from_fold"]
    candidates = np.flatnonzero((fold_of >= min_fold) & (oof >= threshold))
    off = store.split_offsets["train"]
    is_l = {int(r): bool(store.labels_for([off + int(r)])[0]) for r in candidates}
    pattern = {int(r): labels.labels("", off + int(r)).pattern for r in candidates}
    log(f"candidates: {len(candidates):,} OOF alerts in folds >= {min_fold} "
        f"({sum(is_l.values()):,} laundering, {len(candidates) - sum(is_l.values()):,} legitimate)")

    chosen_l, chosen_g, quota = select([int(r) for r in candidates], is_l, pattern, args.laundering, args.legitimate, rng)
    rows = sorted(chosen_l + chosen_g)
    meta = json.loads((ROOT / "data" / "live" / "live_model.json").read_text())
    features = meta["features"]
    cal_path = ROOT / "data" / "live" / "calibration_v2_leakfree.json"
    calibration = json.loads(cal_path.read_text()) if cal_path.exists() else None
    X = load_features(args.root, "train", features, np.array(rows))
    knowledge = load_typology_knowledge()
    retriever = Retriever(store, RetrievalConfig())

    cases, score_gap = {}, 0.0
    for k in sorted({int(fold_of[r]) for r in rows}):
        booster = xgb.Booster()
        booster.load_model(str(args.oof / f"fold_{k}.json"))
        explainer = WhyFlaggedExplainer(booster, features, threshold, calibration, model_name="m4_v2_leakfree")
        builder = CaseBuilder(store, explainer, knowledge, BuilderConfig())
        idx = [i for i, r in enumerate(rows) if fold_of[r] == k]
        built = builder.build_many("train", [rows[i] for i in idx], X[idx])
        for i, c in zip(idx, built):
            score_gap = max(score_gap, abs(c.detector.score - float(oof[rows[i]])))
            c.provenance.update({"detector_in_sample": False, "detector_fold": k, "detector_source": "out-of-fold M4"})
            cases[rows[i]] = retriever.apply(c)
        log(f"fold {k}: built {len(idx):,} cases")
    log(f"max |case score - OOF score| = {score_gap:.2e}")

    audits = [audit_case(cases[r], store) for r in rows]
    leak = sum(1 for a in audits if a["errors"])
    sft_rows, targets, problems, soft = [], [], [], collections.Counter()
    for r in rows:
        c = cases[r]
        lab = labels.labels(c.case_id, off + r, group="true_alert" if is_l[r] else "look_alike")
        output, verdict, reason = target_output(c, lab.is_laundering, lab.pattern)
        report = ReportV3.from_model_output(c, output, {"rubric": RUBRIC_VERSION})
        result = verify(c, report)
        if result.hard:
            problems.append((c.case_id, result.hard[:2]))
        for s in result.soft:
            soft[s.split(" (")[0][:60]] += 1
        lab.target_verdict = verdict
        targets.append({**asdict(lab), "rubric_reason": reason, "target_pattern": output["assessment"]["pattern"],
                        "alert_time": c.as_of, "oof_score": round(float(oof[r]), 6)})
        sft_rows.append((c.as_of, c.case_id, sft_example(c, output)))

    order = sorted(range(len(sft_rows)), key=lambda i: (sft_rows[i][0], sft_rows[i][1]))
    n_val = int(round(args.val_share * len(order)))
    val_ids = {sft_rows[i][1] for i in order[-n_val:]}
    with open(args.out / "sft_train.jsonl", "w") as ft, open(args.out / "sft_val.jsonl", "w") as fv:
        for i in order:
            _, cid, row = sft_rows[i]
            (fv if cid in val_ids else ft).write(json.dumps({"case_id": cid, **row}, separators=(",", ":")) + "\n")
    with open(args.out / "cases.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(cases[r].to_dict(), separators=(",", ":")) + "\n")
    with open(args.out / "targets.jsonl", "w") as f:
        for t in targets:
            f.write(json.dumps({**t, "sft_split": "val" if t["case_id"] in val_ids else "train"}, separators=(",", ":")) + "\n")

    def table(items):
        out = collections.Counter((("laundering" if t["is_laundering"] else "legitimate"), t["target_verdict"]) for t in items)
        return {f"{g}/{v}": out[(g, v)] for g in ("laundering", "legitimate")
                for v in ("SUPPORTED", "NOT_SUPPORTED", "INSUFFICIENT_EVIDENCE")}
    tokens = [estimate_tokens(row["messages"]) for _, _, row in sft_rows]
    answer_tokens = [estimate_tokens(row["messages"][2]["content"]) for _, _, row in sft_rows]
    first_alert = min(t["alert_time"] for t in targets)
    last_alert = max(t["alert_time"] for t in targets)
    val_start = min(t["alert_time"] for t in targets if t["case_id"] in val_ids)
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "prompt_version": PROMPT_VERSION, "rubric": RUBRIC_VERSION,
        "source": "training-period alerts by out-of-fold M4 (folds >= %d), Sep 4 - Sep 12" % min_fold,
        "candidates": {"alerts": int(len(candidates)), "laundering": int(sum(is_l.values())),
                       "legitimate": int(len(candidates) - sum(is_l.values()))},
        "selected": {"cases": len(rows), "laundering": len(chosen_l), "legitimate": len(chosen_g),
                     "laundering_per_pattern": quota},
        "split": {"train": len(rows) - len(val_ids), "val": len(val_ids), "val_from": val_start,
                  "alert_period": [first_alert, last_alert], "rule": "last %.0f%% of alerts by time" % (100 * args.val_share)},
        "groups": dict(collections.Counter(t["group"] for t in targets)),
        "target_verdicts": dict(collections.Counter(t["target_verdict"] for t in targets)),
        "label_by_target_verdict": table(targets),
        "label_by_target_verdict_val": table([t for t in targets if t["case_id"] in val_ids]),
        "rubric_reasons": dict(collections.Counter(t["rubric_reason"] for t in targets)),
        "target_patterns": dict(collections.Counter(t["target_pattern"] for t in targets)),
        "target_pattern_equals_label_when_supported": round(np.mean([t["target_pattern"] == (t["pattern"] or "EMERGING_UNKNOWN")
                                                                    for t in targets if t["target_verdict"] == "SUPPORTED"]), 4),
        "checks": {"cases_with_leakage_errors": leak, "targets_with_hard_verifier_failures": len(problems),
                   "target_soft_flags": dict(soft), "max_abs_score_minus_oof": score_gap},
        "tokens_estimate": {"row_median": int(np.median(tokens)), "row_max": int(max(tokens)),
                            "answer_median": int(np.median(answer_tokens)), "answer_max": int(max(answer_tokens))},
        "hashes": {name: file_sha256(args.out / name) for name in ("sft_train.jsonl", "sft_val.jsonl", "targets.jsonl")},
        "inputs": {"oof_scores": oof_manifest["output"]["sha256"],
                   "data": {k: v.get("sha256") for k, v in store.manifest["splits"].items()},
                   "fold_models": {f"fold_{k}": file_sha256(args.oof / f"fold_{k}.json")
                                   for k in sorted({int(fold_of[r]) for r in rows})}},
        "seed": args.seed,
    }
    text = json.dumps(manifest, indent=2)
    (args.out / "manifest.json").write_text(text)
    committed = ROOT / "data" / "v3" / "sft"
    committed.mkdir(parents=True, exist_ok=True)
    (committed / "manifest.json").write_text(text + "\n")

    print(json.dumps({k: manifest[k] for k in ("candidates", "selected", "split", "target_verdicts",
                                                 "label_by_target_verdict", "rubric_reasons", "target_patterns",
                                                 "target_pattern_equals_label_when_supported", "checks",
                                                 "tokens_estimate")}, indent=1))
    if problems:
        print("examples of hard failures:", problems[:3])
    ok = not problems and not leak and score_gap < 1e-5
    log("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
