"""
Log every detection experiment run so far into MLflow and register the round-2 models.

Nothing is retrained: parameters and metrics come from the saved result JSONs, models from the
saved XGBoost files. Safe to re-run; each run is identified by its run name and skipped if present.

  experiment  aml-transaction-detection
    legacy_*            team models as reported in DATA 298A (test split includes the Sep 17-28
                        laundering-only tail; kept for reference)
    clean_*             same models retrained on the clean split
    pattern_v1_*        + 28 leak-free pattern features (scale_pos_weight 904)
    spw_sweep_*         class-weight sweep (validation PR-AUC only)
    v2_*                + 13 extra features, scale_pos_weight 10, no tree cap
    gnn_graphsage_pna   GNN on raw transaction fields
  registered model  aml-transaction-detector  (v2_leakfree = champion, v2_graph = challenger)

Usage: MLFLOW_TRACKING_URI=http://localhost:5050 python experiments/mlflow/backfill_detection_runs.py
"""

import json
import os
from pathlib import Path

import mlflow
import xgboost as xgb
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
LEGACY = Path(os.getenv("LEGACY_MODELS_DIR", ROOT.parent / "Graph-Based-Fraud-Intelligence-Platform-live" / "data" / "models"))
EXPERIMENT = "aml-transaction-detection"
REGISTERED = "aml-transaction-detector"
SPLIT_NOTE = "clean chronological 70/15/15 on Sep 1-16; Sep 17-28 laundering-only tail removed"

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5050"))
mlflow.set_experiment(EXPERIMENT)
client = MlflowClient()
exp_id = client.get_experiment_by_name(EXPERIMENT).experiment_id


def load(path):
    return json.load(open(path))


def exists(name):
    return bool(client.search_runs([exp_id], f"attributes.run_name = '{name}'", max_results=1))


def operating_metrics(r):
    """Flatten the shared evaluation format (metrics.evaluate_scores / eval_full.py)."""
    m = {"test_pr_auc": r["pr_auc"], "test_roc_auc": r["roc_auc"]}
    if "val_pr_auc" in r:
        m["val_pr_auc"] = r["val_pr_auc"]
    for op, x in r["test_at_thresholds"].items():
        if not x:
            continue
        op = op.replace(".", "")
        for k in ("precision", "recall", "f1", "alerts", "tp", "fp", "fn", "threshold"):
            m[f"{op}_{k}"] = x[k]
    for k, x in r["test_top_k"].items():
        m[f"top{k}_precision"] = x["precision"]
        m[f"top{k}_recall"] = x["recall"]
    return m


def log_run(name, params, metrics, tags, artifacts=(), model_path=None, description=""):
    if exists(name):
        print(f"skip {name} (already logged)")
        return None
    with mlflow.start_run(run_name=name, description=description) as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
        mlflow.set_tags(tags)
        for a in artifacts:
            if Path(a).exists():
                mlflow.log_artifact(str(a))
        if model_path:
            booster = xgb.Booster(); booster.load_model(str(model_path))
            mlflow.xgboost.log_model(booster, name="model")
        print(f"logged {name}")
        return run.info.run_id


XGB_904 = dict(model="xgboost", n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
               colsample_bytree=0.8, scale_pos_weight=904, early_stopping_rounds=20)

# legacy team models (DATA 298A numbers)
for key, n_feat in [("baseline", 11), ("graph_enhanced", 23)]:
    f = LEGACY / f"xgboost_{key}_metrics.json"
    if f.exists():
        t = load(f)["test"]
        log_run(f"legacy_{key}", dict(XGB_904, n_features=n_feat, threshold=t["threshold"]),
                {"test_pr_auc": t["pr_auc"], "test_roc_auc": t["roc_auc"], "default_030_precision": t["precision"],
                 "default_030_recall": t["recall"], "default_030_f1": t["f1_fraud"]},
                {"stage": "legacy", "split": "70/15/15 row order incl. laundering-only tail (inflated)", "leakage": "test tail artifact"},
                [f], description="Team model as reported in DATA 298A. Test split includes the Sep 17-28 laundering-only tail.")

# clean split retrain
ev = load(EXP / "clean_split/results/eval_full.json")
for key, n_feat, feats in [("baseline", 11, "tabular"), ("graph", 23, "tabular + degree + Leiden")]:
    log_run(f"clean_{key}", dict(XGB_904, n_features=n_feat, features=feats), operating_metrics(ev[key]),
            {"stage": "clean_split", "split": SPLIT_NOTE, "leakage": "graph features transductive" if key == "graph" else "none"},
            [EXP / "clean_split/results/eval_full.json"])

# pattern features round 1
r1 = load(EXP / "pattern_features/results/results.json")
for key, feats in [("pattern", "tabular + 28 pattern"), ("pattern_graph", "tabular + 28 pattern + degree + Leiden")]:
    log_run(f"pattern_v1_{key}", dict(XGB_904, n_features=len(r1[key]["features"]), features=feats,
                                      best_iteration=r1[key]["best_iteration"]),
            operating_metrics(r1[key]),
            {"stage": "pattern_v1", "split": SPLIT_NOTE, "leakage": "none" if key == "pattern" else "graph features transductive"},
            [EXP / "pattern_features/results/results.json", EXP / "pattern_features/results/case_level.json"])

# round 2: sweep + final models
r2 = load(EXP / "pattern_features/results/results_v2.json")
for spw, x in r2["sweep"].items():
    log_run(f"spw_sweep_{spw}", dict(model="xgboost", features="tabular + 28 pattern + 13 extra", n_features=52, scale_pos_weight=int(spw),
                                     learning_rate=0.1, max_depth=6, best_iteration=x["best_iteration"]),
            {"val_pr_auc": x["val_pr_auc"]}, {"stage": "spw_sweep", "split": SPLIT_NOTE, "leakage": "none"})
case2 = load(EXP / "pattern_features/results/case_level_v2.json")
for key, feats in [("v2_leakfree", "tabular + 28 pattern + 13 extra"), ("v2_graph", "tabular + 28 pattern + 13 extra + degree + Leiden")]:
    r = r2[key]
    m = operating_metrics(r)
    for op, x in case2[key].items():
        m[f"{op.replace('.', '')}_scheme_recall"] = x["attempt_recall"]
    acc = EXP / f"pattern_features/results/account_{key}.json"
    if acc.exists():
        a = load(acc)
        m.update(account_pr_auc=a["test_pr_auc"], account_pr_auc_maxscore_rule=a["test_pr_auc_max_score_baseline"],
                 top2000_accounts_laundering_txns_reached=a["top_k_accounts"]["2000"]["laundering_txns_reached"])
    rid = log_run(key, dict(model="xgboost", features=feats, n_features=len(r["features"]), scale_pos_weight=r["scale_pos_weight"],
                            learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                            n_estimators_max=4000, early_stopping_rounds=100, best_iteration=r["best_iteration"]),
                  m, {"stage": "round2", "split": SPLIT_NOTE, "leakage": "none" if key == "v2_leakfree" else "graph features transductive"},
                  [EXP / "pattern_features/results/results_v2.json", EXP / "pattern_features/results/case_level_v2.json", acc],
                  model_path=EXP / f"pattern_features/data/models/xgboost_{key}.json")
    if rid:
        mv = mlflow.register_model(f"runs:/{rid}/model", REGISTERED)
        client.set_model_version_tag(REGISTERED, mv.version, "run", key)
        client.set_registered_model_alias(REGISTERED, "champion" if key == "v2_leakfree" else "challenger", mv.version)
        print(f"registered {REGISTERED} v{mv.version} ({key})")

# GNN
g = load(EXP / "gnn/results/gnn_results.json")
log_run("gnn_graphsage_pna", dict(model="gnn", architecture="2-layer GraphSAGE + PNA-style mean/max aggregation", inputs="raw transaction fields",
                                  sampled_neighbours=g["params"]["S"], hidden=g["params"]["H"], neg_per_pos=g["params"]["neg_per_pos"],
                                  epochs_run=len(g["history"])),
        dict(operating_metrics(g), **{f"epoch_val_pr_auc_{h['epoch']}": h["val_pr_auc"] for h in g["history"]}),
        {"stage": "gnn", "split": SPLIT_NOTE, "leakage": "snapshot protocol (Altman et al.)"},
        [EXP / "gnn/results/gnn_results.json", EXP / "gnn/model.pt"])
print("done")
