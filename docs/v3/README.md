# AML investigator v3: what it is, what we decided, where everything is

Read this first if you are joining the final-stage work. Reproduction steps are in [REPRODUCE.md](REPRODUCE.md);
every model and dataset hash is in [`data/v3/model_registry.json`](../../data/v3/model_registry.json).

## 1. What the system does
1. **Detector (M4):** an XGBoost model with leak-free graph and pattern features scores every transaction.
   A score of 0.773 or more raises an alert (threshold chosen on the validation period).
2. **Case builder:** for each alert it collects point-in-time evidence: nothing after the alert's timestamp and no label-derived
   fields. Evidence items have IDs such as `ev_cycle`, `ev_flow_in`, `ev_counterparties`, `ev_pair`, plus the detector score and
   its top SHAP reasons.
3. **Investigator (LLM):** reads the case and writes a structured report: verdict (`SUPPORTED` / `NOT_SUPPORTED` /
   `INSUFFICIENT_EVIDENCE`), pattern, risk, supporting and contradicting claims that each cite evidence IDs, what is missing,
   and recommended actions.
4. **Verifier:** checks every citation, the structure and that claims match the evidence. One retry; if it still fails, the
   rules report is used. An analyst always confirms before an alert is closed.

## 2. Why v3 exists (what was wrong with v2)
The Demo 2 / Workbook 2 investigator (Gemma, evaluated on 50 cases in Colab) looked strong but:
- the 50 benchmark cases were 40 laundering / 10 legitimate and hand-picked, so saying "suspicious" every time scored 0.80 accuracy;
- Gemma v2 was trained on 100 laundering-only rows whose target was always SUSPICIOUS, so it never cleared a false positive (0/15 live);
- training cases carried `community_fraud_rate` (computed from the labels) and graph data from the future;
- it ran on Colab with ngrok, and p90 latency was 142.8 s against a 120 s target.

v3 rebuilt the data, the targets, the evaluation and the serving to answer those grader comments.

## 3. Key decisions
| Decision | Why |
|---|---|
| Time splits: train Sep 4–12, dev Sep 12–15, test Sep 15–17 | No future information; the test period is unseen |
| Dev set 400 real M4 alerts (327 / 73), test set 500 (389 / 111), sampled in proportion to real alerts | Realistic class mix, not hand-picked |
| Training targets come from a rubric over the evidence, separate from the true label | The model learns to argue from evidence, including "insufficient evidence" |
| Score dropout: the detector score (and sometimes its reasons) is hidden in about half the training cases | The score alone predicts the target (AUC 0.83), so models copied it; dropout forces them to read the evidence |
| Score-only and rules baselines | Show whether the LLM adds anything over the detector score and over fixed checks |
| Test set run exactly once, with the plan committed first | An unbiased final number |
| Final model: **Llama 3.1 8B + score-dropout adapter**, chosen on dev | Best balanced accuracy, clears the most false positives, 3× faster than Gemma |

## 4. Results
**Dev (400 cases), used for all choices**
| Investigator | Kept laundering | Cleared legitimate | Balanced acc | Score hidden | Score + reasons hidden |
|---|---|---|---|---|---|
| Rules | .609 | .753 | .681 | – | – |
| Score-only | .587 | .699 | .643 | – | – |
| Llama v3 | .792 | .644 | .718 | .626 | .641 |
| **Llama dropout** | .719 | .753 | **.736** | .662 | .688 |
| Gemma dropout | .633 | .562 | .597 | .615 | .555 |

**Frozen test (500 cases), run once on Dec 1 (`results/final_v3.json`, tag `final-test-v1`)**
| Investigator | Kept laundering | Cleared legitimate | Precision | Balanced acc [95% CI] | p90 latency |
|---|---|---|---|---|---|
| Rules | .640 | .739 | .896 | .689 [.643, .739] | – |
| Score-only | .620 | .703 | .956 | .661 [.612, .706] | – |
| **Llama dropout (final)** | .720 | .775 | .943 | **.747** [.702, .788] | 8.1 s |
| Llama v3 | .769 | .721 | .920 | .745 [.698, .792] | 8.0 s |
| Gemma dropout | .666 | .441 | .935 | .554 [.500, .606] | 27.6 s |

Final model vs rules +0.058 [+0.006, +0.107]; vs score-only +0.086 [+0.034, +0.140] (paired bootstrap). All reports parse,
citation validity is 100%.

**How to read Gemma:** it matches the rubric targets best (0.71 on dev) and does not lean on the score, but it answers
`INSUFFICIENT_EVIDENCE` far more often (19% vs 3%), which costs it on the true outcome.

**Known limits:** pattern names are right only about half the time (the verdict is reliable, the exact typology is not);
about 5% of SUPPORTED reports carry a verifier warning; the wording follows the training phrasebook rather than free prose.

## 5. Where things are
| What | Where |
|---|---|
| Code | `dev` branch. v3 code: `src/aml/v3/`, `scripts/v3/`, `gpu/`, dashboard page `frontend/src/pages/InvestigatorV3Page.tsx` |
| Plans, sets, registry | `data/v3/` (`final_test_plan.json`, `eval_sets/`, `model_registry.json`, `score_baseline.json`) |
| Final results | `results/final_v3.json` |
| Adapters, reports, cases, training data, MLflow store | Drive `DATA298B/v3_final` (README there has checksums) |
| Inputs to rebuild cases (4.2 GB) | Drive `DATA298B/v3_pipeline_inputs` |
| GPU runs | Modal, three workspaces in turn (see `v3_final/README.md`) |

## 6. What each task needs
| Task | Needs |
|---|---|
| Read results, write the report | This file + Drive `v3_final` |
| Run the dashboard (v3 page) | Repo + `v3_final/cases` and `v3_final/reports/dev` (no logins) |
| Recompute any table | Repo + `v3_final` (no GPU, ~1 min) |
| Rebuild cases or training data | Repo + `v3_pipeline_inputs` + IBM AML `HI-Medium_Patterns.txt` (Kaggle) |
| Run a model live, or retrain (optional) | Your own Modal account + a Hugging Face token with the Llama 3.1 licence accepted, stored as the Modal secret `huggingface` |

Open work: #51 live endpoint, #54 dashboard, #55 tests, #58 MLflow on DagsHub, #60–#62 report.
