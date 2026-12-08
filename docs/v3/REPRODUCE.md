# Reproducing the v3 results (#59)

Four levels, from one minute on a laptop to a full GPU rerun. Each level only needs what is listed for it.
**Levels 1 and 2 reproduce every reported number without a GPU.** The saved adapters on Drive are the trained models and
the saved reports are what they produced, so nobody needs to retrain anything. Level 4 is optional.
Hashes for every model and dataset: [`data/v3/model_registry.json`](../../data/v3/model_registry.json).
Context and results: [README.md](README.md).

## Setup (all levels)
```bash
git clone https://github.com/aryaMehta26/Graph-Based-Fraud-Intelligence-Platform.git && cd Graph-Based-Fraud-Intelligence-Platform
git checkout dev                      # or the tag final-test-v1 for the exact test-run code
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
Download `DATA298B/v3_final` from Drive and check a few files against its README (`shasum -a 256 <file>`).
Below, `V3=<path to v3_final>`.

## Level 1: recompute the frozen test table from the saved reports (no GPU, ~1 min)
```bash
for r in rules score-only llama31-8b-v3-dropout llama31-8b-v3 gemma4-31b-v3-dropout; do
  .venv/bin/python scripts/v3/results_from_reports.py --set test --final-test-run \
      --reports $V3/reports/test/${r}_test.jsonl --cases $V3/cases --results recomputed.json
done
```
`recomputed.json` matches `results/final_v3.json` on every metric and confidence interval (latency differs in the
5th decimal because reports store rounded latency). Checked on a clean checkout of `final-test-v1` on Dec 1.
The same works for dev: `--set dev --reports $V3/reports/dev/llama31-8b-v3-dropout_dev.jsonl` (no `--final-test-run`).

## Level 2: rerun the deterministic investigators on dev (no GPU, seconds)
```bash
.venv/bin/python scripts/v3/evaluate.py --set dev --investigator rules      --cases $V3/cases --out out
.venv/bin/python scripts/v3/evaluate.py --set dev --investigator score-only --cases $V3/cases --out out
```
Expected balanced accuracy: rules 0.681, score-only 0.643. Do not rerun anything on `--set test`: the test set is frozen
and was scored once under `data/v3/final_test_plan.json`.

## Level 3: rebuild the cases and the training data (no GPU, ~1 h)
Needs `DATA298B/v3_pipeline_inputs` copied into the repo (it holds `experiments/clean_split/data/processed/` and
`experiments/pattern_features/data/`) and the IBM AML pattern file `HI-Medium_Patterns.txt` from Kaggle
(`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`, version 8).
```bash
export AML_PATTERN_FILE=/path/to/HI-Medium_Patterns.txt
.venv/bin/python scripts/v3/oof_scores.py            # M4 out-of-fold scores on the training split -> artifacts/v3/oof/
.venv/bin/python scripts/v3/build_cases.py           # point-in-time cases + leakage audit -> artifacts/v3/cases/
.venv/bin/python scripts/v3/make_eval_sets.py        # dev / dev_mini / test manifests -> data/v3/eval_sets/
.venv/bin/python scripts/v3/build_sft.py             # 2,400 training cases with rubric targets -> artifacts/v3/sft/
.venv/bin/python scripts/v3/build_sft_dropout.py     # score-dropout variant used by the final model
.venv/bin/python scripts/v3/fit_score_baseline.py    # score-only cut-off -> data/v3/score_baseline.json
```
Check: the `case_content` and `labels` hashes in the rebuilt `data/v3/eval_sets/*.json` and the SFT file hashes match
`data/v3/model_registry.json`.

## Level 4 (optional): run models on GPU (Modal, paid or free credits)
Only needed to see a model answer new cases live, or to retrain. Needs a Modal account (`modal token new`), a
Hugging Face token with the Llama 3.1 licence accepted, and:
```bash
modal secret create huggingface HF_TOKEN=<your token>        # type it in your own terminal
modal volume create aml-v3
modal volume put aml-v3 $V3/cases /cases
```
Every command prints its plan and cost and does nothing on the GPU without `--yes`.

**4a. Run the saved adapters (no training, ~10 min, ~$1).** Upload the adapter from Drive and evaluate it:
```bash
modal volume put aml-v3 $V3/adapters/llama31-8b-v3-dropout /adapters/llama31-8b-v3-dropout
modal run --detach gpu/modal_app.py --action eval --model meta-llama/Llama-3.1-8B-Instruct \
    --run llama31-8b-v3-dropout --set dev --gpu H100 --yes
```
The dev metrics come out within sampling noise of the saved ones; small differences come from GPU nondeterminism.

**4b. Retrain (optional, ~$6 for Llama, ~$10 for Gemma).** Also upload the training data: `modal volume put aml-v3 $V3/sft /sft`.
```bash
# final model: Llama 3.1 8B, score dropout, 2 epochs (~86 min on H100, ~$6)
modal run --detach gpu/modal_app.py --action train --model meta-llama/Llama-3.1-8B-Instruct \
    --run llama31-8b-v3-dropout --epochs 2 --data dropout --gpu H100 --yes
# dev evaluation in three views on one server start (~10 min)
modal run --detach gpu/modal_app.py --action eval --model meta-llama/Llama-3.1-8B-Instruct \
    --run llama31-8b-v3-dropout --set dev --hides ";score;score+reasons" --gpu H100 --yes
# Gemma 4 31B: same flags with --model google/gemma-4-31B-it --epochs 1 (~2.5 h, ~$10)
```
Results land on the volume (`/v3/results`, `/v3/reports`, `/adapters/<run>`). Fetch them with
`modal volume get aml-v3 /v3 <dir>` and log them with `scripts/v3/log_modal_results.py --dir <dir>`.
Training resumes from the newest checkpoint (every 20 steps) if a run stops. GPU training is not bit-for-bit
deterministic, so a retrained adapter will differ slightly; the saved adapters are the ones behind the reported numbers.

## Dashboard with the saved results
```bash
mkdir -p artifacts/v3/modal/v3/reports && cp $V3/reports/dev/*.jsonl artifacts/v3/modal/v3/reports/
cp -R $V3/cases artifacts/v3/cases
# optional, for the Case workflow page's account view and source-of-funds check (needs v3_pipeline_inputs, ~5 s):
.venv/bin/python scripts/v3/build_case_accounts.py
V3_ARTIFACTS=$PWD/artifacts/v3 .venv/bin/python scripts/live_dashboard_api.py     # API on :8765
cd frontend && npm install && npm run dev                                           # open the printed URL, page #/v3
```

## MLflow
`$V3/mlflow` holds every run: training (`aml-investigator-sft`), dev evaluations (`aml-investigator-v3`), the frozen test
(`aml-investigator-v3-final-test`) and the M4 out-of-fold folds (`m4-oof-train`).
```bash
.venv/bin/mlflow ui --backend-store-uri sqlite:///$V3/mlflow/mlflow.db
```
Artifact links inside the store point to the original folder; the metrics and parameters display without them.
