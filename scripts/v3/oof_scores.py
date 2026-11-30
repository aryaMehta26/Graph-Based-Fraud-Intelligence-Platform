"""Chronological out-of-fold M4 scores on the training period (#39).

The deployed M4 booster was trained on the whole training split, so its scores on training rows are
in-sample and overconfident. SFT v3 (#43) needs realistic alerts from the training period, in
particular legitimate payments that M4 would really flag (look-alikes), so this script re-scores the
training period with forward-chaining folds:

  the 22.3M training rows (time order) are cut into K equal blocks; block k is scored by a model
  trained only on blocks 1..k-1, with the deployed recipe (52 leak-free features, max_depth 6,
  subsample/colsample 0.8, scale_pos_weight 10, eta 0.05) and the deployed number of trees (611,
  fixed: no early stopping, so nothing from the validation period is used). Block 1 has no earlier
  data and stays unscored (NaN).

Every score therefore comes from a model that never saw that row or anything after it.

Writes (gitignored) artifacts/v3/oof/train_oof_scores.npy (float32, one per training row, NaN for
block 1) and train_oof_manifest.json; with --mlflow, one MLflow run per fold.

Fold 1 (trained on Sep 1 alone) scores at chance: on the first day every account is new, so the
history features mean something else. Only folds >= --min-fold (default 2) are marked usable for
selecting SFT cases; the manifest records that range.

    python scripts/v3/oof_scores.py [--root REPO] [--folds 5] [--mlflow]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.aml.v3.features import load_features  # noqa: E402
from src.aml.v3.history import default_split_dir, file_sha256  # noqa: E402

PARAMS = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", max_depth=6, subsample=0.8,
              colsample_bytree=0.8, seed=42, nthread=-1, scale_pos_weight=10, eta=0.05)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def at_threshold(y, p, thr):
    flag = p >= thr
    tp = int(np.sum(flag & (y == 1)))
    return {"alerts": int(flag.sum()), "tp": tp, "fp": int(flag.sum()) - tp,
            "precision": tp / max(int(flag.sum()), 1), "recall": tp / max(int(y.sum()), 1)}


def usable_mask(folds, n, min_fold):
    """Rows whose fold model had at least ``min_fold`` blocks of history. A model trained on the first
    day alone is unusable: every account is new then, so the history features mean something else."""
    mask = np.zeros(n, bool)
    for f in folds:
        if f["fold"] >= min_fold:
            mask[f["score_rows"][0]:f["score_rows"][1]] = True
    return mask


def main() -> int:
    import xgboost as xgb
    from sklearn.metrics import average_precision_score, roc_auc_score

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT, help="repo folder holding the local data files")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=None, help="trees per fold (default: the deployed booster's)")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "v3" / "oof")
    ap.add_argument("--mlflow", action="store_true")
    ap.add_argument("--save-models", action="store_true", help="also save each fold's booster (fold_<k>.json)")
    ap.add_argument("--min-fold", type=int, default=2,
                    help="first fold whose scores are used to pick SFT cases (fold 1 trains on one day only)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    meta = json.loads((ROOT / "data" / "live" / "live_model.json").read_text())
    features, threshold = meta["features"], float(meta["review_threshold"])
    deployed = xgb.Booster()
    deployed.load_model(str(ROOT / "data" / "live" / "xgboost_v2_leakfree.json"))
    rounds = args.rounds or deployed.num_boosted_rounds()

    split_path = default_split_dir(args.root) / "split_train.parquet"
    meta_df = pd.read_parquet(split_path, columns=["Timestamp", "Is Laundering"])
    y = meta_df["Is Laundering"].to_numpy(np.int8)
    ts = meta_df["Timestamp"]
    n = len(y)
    X = load_features(args.root, "train", features)
    log(f"train: {n:,} rows, {int(y.sum()):,} laundering; {len(features)} features; {rounds} trees per fold")

    in_sample = np.concatenate([deployed.predict(xgb.DMatrix(X[i:i + 2_000_000], feature_names=features))
                                for i in range(0, n, 2_000_000)])
    bounds = [round(k * n / args.folds) for k in range(args.folds + 1)]
    oof = np.full(n, np.nan, np.float32)
    folds = []
    for k in range(1, args.folds):
        lo, hi = bounds[k], bounds[k + 1]
        t = time.time()
        dtrain = xgb.QuantileDMatrix(X[:lo], label=y[:lo], feature_names=features)
        booster = xgb.train(PARAMS, dtrain, rounds)
        del dtrain
        if args.save_models:
            booster.save_model(str(args.out / f"fold_{k}.json"))  # used by #43 for out-of-fold SHAP
        p = booster.predict(xgb.DMatrix(X[lo:hi], feature_names=features))
        oof[lo:hi] = p
        yk = y[lo:hi]
        fold = {
            "fold": k, "train_rows": [0, lo], "score_rows": [lo, hi],
            "train_period": [str(ts.iloc[0]), str(ts.iloc[lo - 1])], "score_period": [str(ts.iloc[lo]), str(ts.iloc[hi - 1])],
            "train_laundering": int(y[:lo].sum()), "score_laundering": int(yk.sum()),
            "pr_auc": float(average_precision_score(yk, p)), "roc_auc": float(roc_auc_score(yk, p)),
            "in_sample_pr_auc": float(average_precision_score(yk, in_sample[lo:hi])),
            "at_review_threshold": at_threshold(yk, p, threshold),
            "in_sample_at_review_threshold": at_threshold(yk, in_sample[lo:hi], threshold),
            "seconds": round(time.time() - t, 1),
        }
        folds.append(fold)
        a, b = fold["at_review_threshold"], fold["in_sample_at_review_threshold"]
        log(f"fold {k}: train {lo:,} rows -> score {hi - lo:,} rows ({fold['score_period'][0][:16]} .. "
            f"{fold['score_period'][1][:16]}): PR-AUC {fold['pr_auc']:.3f} (in-sample {fold['in_sample_pr_auc']:.3f}), "
            f"alerts {a['alerts']:,} precision {a['precision']:.3f} (in-sample {b['alerts']:,} / {b['precision']:.3f})")

    scored = ~np.isnan(oof)
    usable = usable_mask(folds, n, args.min_fold)
    overall = {
        "scored_rows": int(scored.sum()), "unscored_rows_block_1": int((~scored).sum()),
        "pr_auc": float(average_precision_score(y[scored], oof[scored])),
        "at_review_threshold": at_threshold(y[scored], oof[scored], threshold),
        "in_sample_at_review_threshold": at_threshold(y[scored], in_sample[scored], threshold),
        "usable_for_selection": {"from_fold": args.min_fold, "rows": int(usable.sum()),
                                 "period": [str(ts.iloc[int(np.flatnonzero(usable)[0])]), str(ts.iloc[int(np.flatnonzero(usable)[-1])])],
                                 "at_review_threshold": at_threshold(y[usable], oof[usable], threshold)},
    }
    np.save(args.out / "train_oof_scores.npy", oof)
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "method": "forward-chaining folds over the training split",
        "folds": args.folds, "rounds_per_fold": rounds, "params": PARAMS, "features": features,
        "review_threshold": threshold, "inputs": {"split_train": file_sha256(split_path),
                                                  "deployed_model": file_sha256(ROOT / "data" / "live" / "xgboost_v2_leakfree.json")},
        "output": {"file": "train_oof_scores.npy", "rows": n, "sha256": file_sha256(args.out / "train_oof_scores.npy"),
                   "nan_means": "block 1 (no earlier data to train on)"},
        "per_fold": folds, "overall": overall,
    }
    (args.out / "train_oof_manifest.json").write_text(json.dumps(manifest, indent=2))
    a, b = overall["at_review_threshold"], overall["in_sample_at_review_threshold"]
    log(f"overall on {overall['scored_rows']:,} scored rows: PR-AUC {overall['pr_auc']:.3f}; at the review threshold "
        f"{a['alerts']:,} alerts ({a['tp']:,} laundering, {a['fp']:,} legitimate, precision {a['precision']:.3f}) vs "
        f"in-sample {b['alerts']:,} ({b['fp']:,} legitimate)")

    if args.mlflow:
        import mlflow
        uri = os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{(ROOT / 'artifacts' / 'v3' / 'mlflow' / 'mlflow.db').resolve()}"
        (ROOT / "artifacts" / "v3" / "mlflow").mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(uri)
        name = "m4-oof-train"
        if mlflow.get_experiment_by_name(name) is None:
            mlflow.create_experiment(name, artifact_location=(ROOT / "artifacts" / "v3" / "mlflow" / "artifacts").resolve().as_uri())
        mlflow.set_experiment(name)
        for f in folds:
            with mlflow.start_run(run_name=f"fold_{f['fold']}"):
                mlflow.log_params({**{k: v for k, v in PARAMS.items()}, "rounds": rounds, "train_rows": f["train_rows"][1],
                                   "score_rows": f["score_rows"][1] - f["score_rows"][0]})
                mlflow.log_metrics({"pr_auc": f["pr_auc"], "roc_auc": f["roc_auc"], "in_sample_pr_auc": f["in_sample_pr_auc"],
                                    "alerts": f["at_review_threshold"]["alerts"],
                                    "precision_at_threshold": f["at_review_threshold"]["precision"],
                                    "recall_at_threshold": f["at_review_threshold"]["recall"]})
        log(f"logged {len(folds)} fold runs to MLflow experiment {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
