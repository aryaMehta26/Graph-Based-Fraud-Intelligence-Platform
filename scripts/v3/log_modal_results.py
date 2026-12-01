"""Log evaluation and training results copied back from Modal into the laptop's MLflow store.

Modal containers cannot reach the laptop, so runs on Modal write plain files to the volume and this
script logs them afterwards. It is idempotent: runs already logged (mlflow_run_id set) are skipped,
and the ids are written back into the results file.

    modal volume get aml-v3 /v3 artifacts/v3/modal --force
    python scripts/v3/log_modal_results.py [--dir artifacts/v3/modal]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.aml.v3.evaluation import RunConfig, log_mlflow  # noqa: E402
from src.aml.v3.schemas import ResultsFile  # noqa: E402


def _logged(run_name: str, uri: str, experiment: str = "aml-investigator-v3") -> bool:
    """True when an evaluation run of this name is already in MLflow (a fresh download of the
    results file from the volume does not carry the run ids)."""
    import mlflow

    mlflow.set_tracking_uri(uri)
    exp = mlflow.get_experiment_by_name(experiment)
    return bool(exp) and mlflow.search_runs([exp.experiment_id], filter_string=f"tags.mlflow.runName = '{run_name}'").shape[0] > 0


def log_training(meta_path: Path, uri: str) -> str:
    import mlflow

    meta = json.loads(meta_path.read_text())
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("aml-investigator-sft")
    run_name = meta_path.parent.name
    if mlflow.search_runs(filter_string=f"tags.mlflow.runName = '{run_name}'").shape[0]:
        return ""
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({k: v for k, v in meta.items() if not isinstance(v, (dict, list, float))})
        mlflow.log_metrics({k: v for k, v in meta.items() if isinstance(v, float)})
        mlflow.log_artifact(str(meta_path))
        return run.info.run_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "artifacts" / "v3" / "modal")
    a = ap.parse_args()
    uri = os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{(ROOT / 'artifacts' / 'v3' / 'mlflow' / 'mlflow.db').resolve()}"
    (ROOT / "artifacts" / "v3" / "mlflow").mkdir(parents=True, exist_ok=True)
    for meta in sorted(a.dir.rglob("adapters/*/train_meta.json")):
        rid = log_training(meta, uri)
        print(f"train {meta.parent.name}: " + (f"logged {rid}" if rid else "already logged"))
    for results_path in sorted(a.dir.rglob("results/*.json")):
        rf = ResultsFile.from_json(results_path.read_text())
        changed = False
        for r in rf.runs:
            if r.mlflow_run_id or _logged(r.name, uri):
                continue
            reports = results_path.parent.parent / "reports" / f"{r.name}.jsonl"
            cfg = RunConfig(name=r.name, split=r.split, variant=r.variant, investigator="backend", model=r.model,
                            backend=r.backend, extra={"source": "modal"})
            r.mlflow_run_id = log_mlflow(cfg, r, [p for p in (reports,) if p.exists()], uri)
            changed = True
            print(f"eval {r.name}: logged {r.mlflow_run_id}")
        if changed:
            results_path.write_text(rf.to_json())


if __name__ == "__main__":
    main()
