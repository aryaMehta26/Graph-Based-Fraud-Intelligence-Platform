# Fact sheet: every number for the final report, slides, poster and video

Use only these numbers, so the report, slides, poster and app agree (#62). Each section names its source. If a number
is not here, check the source file before using it. "WB2" means our Workbook 2 (docs/workbook2/Team2-Workbook2.docx).

## 1. Title page
- **Title:** AI-Driven Real-Time Fraud Detection and Trend Mitigation
- **Team, alphabetical by last name:** Prajwal Dambalkar, Om Dankhara, Keith Rajesh Gonsalves, Aishwarya Iyer
  (Arya Mehta is not in DATA 298B and is left off.)
- **Advisors (approval page):** Dr. Simon Shim and Dr. Lee C. Chang (DATA 298B Sec 21 instructors)
- **Date:** December 2026. **Copyright:** © 2026
- **File name:** `Team2-Final Report.docx`. **Due:** Sat Dec 5, 11:00 am.

## 2. Dataset (IBM AML HI-Medium, Kaggle; Altman et al. 2023)
| Fact | Value | Source |
|---|---|---|
| Transactions | 31,898,238 (Sep 1-28, 2022) | transactions_clean.parquet |
| Accounts | 1,758,573 | 298A / WB2 4.1.1 |
| Laundering transactions | 35,230 (0.11%, about 1 in 904) | WB2 4.1.1 |
| Documented laundering attempts | 2,756 in HI-Medium_Patterns.txt, 8 typologies | WB2 Table 4.1 |
| Typologies | FAN-IN, FAN-OUT, CYCLE, GATHER-SCATTER, SCATTER-GATHER, BIPARTITE, STACK, RANDOM | |
| Self-loops (sender = receiver) | 2,561,860 (8.03%); kept in the transaction table, dropped only for the graph | checked Dec 3 |
| Graph | 29,336,378 edges after self-loops; Neo4j (Account)-[:SENT]->(Transaction)-[:RECEIVED_BY]->(Account), 1.76M + 29.3M nodes | transactions_graph.parquet, WB2 |
| Leiden communities | 66,227 (WB2; the 298A report said 66,740, use 66,227) | WB2 4.1.2 |
| ACH share | 87% of laundering is ACH, 38% of all transactions | WB2 4.5.4, 298A |
| Missing values | none | 298A |
| Undocumented laundering | 12,487 of 31,146 laundering rows in the window (40%) belong to no documented attempt | build log #38 |

## 3. Splits (clean, time-ordered)
| Split | Dates | Rows | Note |
|---|---|---|---|
| Train | Sep 1-12 | 22,328,766 | |
| Validation | Sep 12-15 | 4,784,736 | threshold and every model choice |
| Test (clean) | Sep 15-17 | 4,783,688, of which 4,580 laundering | the Sep 17-28 tail (6,987 rows, 58% laundering) is excluded |

**Why the tail is excluded (the "evaluation fix", WB2 4.5.1):** after Sep 16 the simulator makes almost no normal
transactions, so the 298A test split was inflated: PR-AUC 0.462 and recall 99.2% there become PR-AUC 0.251 and F1 0.274
on the clean split. The 298A numbers must not be reused.

## 4. Detection models on the clean test period (WB2 Table 4.8)
P, R, F1 are for the laundering class; thresholds chosen on validation. Accuracy is not reported (99.9% for a model
that catches nothing).

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Macro F1 | Alerts/day |
|---|---|---|---|---|---|---|---|
| M1 Baseline XGBoost (11 tabular) | 0.026 | 0.901 | - | 0.000 | 0.000 | 0.500 | 0 |
| M2 Graph-enhanced XGBoost (298A) | 0.251 | 0.978 | 0.503 | 0.188 | 0.274 | 0.637 | 883 |
| M3 GNN (GraphSAGE/PNA) | 0.379 | 0.979 | 0.658 | 0.302 | 0.413 | 0.707 | 1,082 |
| **M4 Pattern-feature XGBoost (deployed)** | **0.563** | 0.985 | 0.777 | 0.485 | **0.597** | 0.799 | 1,473 |
| M5 Pattern + graph XGBoost (best offline) | 0.593 | 0.985 | 0.839 | 0.529 | 0.649 | 0.824 | 1,487 |

- **M4 settings:** 52 features (11 tabular + 41 leak-free), depth 6, lr 0.05, best iteration 610, minority weight 10, threshold 0.773 (F1-optimal on validation), HIGH threshold 0.899.
- **M4 at its threshold:** 2,859 alerts in the test period (2,222 laundering, 637 legitimate); reaches 89.8% of active schemes; top 2,000 by score are 91.9% laundering.
- **M5 is not deployable live:** its graph features use test-period edges (grader comment WB2 4.3). M4 is the deployed model.
- **Class-weight sweep (validation PR-AUC):** weight 1: 0.571; 10: **0.612**; 50: 0.595; 904 (298A): 0.521.
- **Overfitting check (PR-AUC train/val/test):** M4 0.559 / 0.614 / 0.563; M5 0.640 / 0.639 / 0.593. Train is not above validation for M4; for M5, train 0.640 is just above validation 0.639 (WB2 Fig 6.3 claimed otherwise; this is graded error #60).
- **Per-typology recall (M4 / M5):** SCATTER-GATHER 0.94/0.96, FAN-OUT 0.90/0.94, GATHER-SCATTER 0.89/0.92, FAN-IN 0.81/0.84, CYCLE 0.77/0.85, RANDOM 0.70/0.84, STACK 0.69/0.81, BIPARTITE 0.63/0.78.
- **Documented vs undocumented (M4, test):** recall 80.4% on documented schemes (2,216 / 2,757) vs 0.3% (6 / 1,823) on undocumented laundering rows. Unseen-pattern detection (#56) was not built: state it as a limitation and future work (anomaly detector, e.g. Isolation Forest).
- **Calibration:** raw M4 scores are overconfident (test Brier 0.00137, worse than the base rate 0.00096); isotonic calibration on validation gives 0.00055. The app shows calibrated probability.
- **What M4 relies on:** "Paid by ACH" is the top SHAP reason on 2,814 of the 2,859 test alerts.

## 5. Live replay (dashboard)
- `data/live/replay_v2_leakfree.parquet`: 200,000 real test-period payments, Sep 15 01:24-03:58, scored by M4.
- 68 alerts at threshold 0.7733, all matched to prebuilt cases. Labels are never shown in replay.
- Keith's demo branch Cases queue: 165 "live" cases = validation and replay alerts where at least 4 of the 11 code checks are unusual (chosen by that rule, never by label). Each case's report is written live by the final model.

## 6. Why the investigator was rebuilt (v2, Workbook 2 / Demo 2)
- Gemma-4 31B v2 cleared **0 of 15** false positives on the 68 live alerts, typology accuracy 11.3%, complete JSON 57/68 (84%), p90 latency 142.8 s against a 120 s target.
- Cause: its adapter was trained on 100 laundering-only rows (500 steps, 38.5 epochs) whose target was always SUSPICIOUS/HIGH/0.85, with label-derived `community_fraud_rate` and future graph data in the context.
- The 50-case benchmark was 40 laundering / 10 legitimate and hand-picked, so always answering "suspicious" scored 0.80 accuracy.
- It ran on Colab through ngrok, not inside a controlled deployment.

## 7. Investigator v3 (final)
**Pipeline:** M4 alert → point-in-time case (11 evidence items, nothing after the alert time, no labels) → LLM report
(verdict SUPPORTED / NOT_SUPPORTED / INSUFFICIENT_EVIDENCE, pattern, risk, cited claims for and against, missing
information, actions) → verifier (citations, numbers, schema, 1 retry, else rules report) → analyst decides.

**Cases and leakage audit:** 3,523 val, 2,859 test, 2,000 train cases. 0 future rows, 0 label fields; a brute-force recount of 150 cases per split had 0 mismatches; flipping every label changed 0 cases. Evidence is 3,900-5,300 tokens of a 6,000 budget; retrieval takes 1-4 ms per case.

**Evaluation sets (stratified, real alert mix, hashed):**
| Set | Source | Cases | Laundering / legitimate | Use |
|---|---|---|---|---|
| dev | validation | 400 | 327 / 73 | every choice |
| dev_mini | dev subset | 50 | 41 / 9 | GPU smoke test |
| test | test period | 500 | 389 / 111 | frozen, tag `test-set-v1`, run once on Dec 1 (tag `final-test-v1`) |

**Training data (SFT v3):** 2,400 training-period alerts (Sep 4-12) chosen by out-of-fold M4 scores: 1,400 laundering (about 171 per typology + 28 undocumented) and 1,000 legitimate look-alikes. Split 2,160 train / 240 val by time. Targets come from an evidence rubric, not from the label alone:

| Label | SUPPORTED | NOT_SUPPORTED | INSUFFICIENT_EVIDENCE |
|---|---|---|---|
| Laundering (1,400) | 1,071 | 0 | 329 |
| Legitimate (1,000) | 0 | 830 | 170 |

- Out-of-fold scores: 5 forward-chaining time blocks; fold PR-AUC 0.009 / 0.324 / 0.532 / 0.612; only folds 2+ used.
- **Score dropout:** the detector score alone predicts the rubric target (AUC 0.83), so models copied it. In the dropout set the score is hidden in about half the training rows (train 1,061 full / 556 score hidden / 543 score + reasons hidden).

**Training runs (Modal, QLoRA rank 16, 4-bit):**
| Run | Base | GPU | Steps | Time | Train / val loss |
|---|---|---|---|---|---|
| Llama v3 | Llama 3.1 8B Instruct | H100 | 270 (2 epochs) | 88 min | 0.051 / 0.009 |
| **Llama dropout (final)** | Llama 3.1 8B Instruct | H100 | 270 (2 epochs) | 86 min | 0.051 / 0.0092 |
| Gemma dropout | Gemma 4 31B-it (language model only, 122M LoRA params) | H100 | 135 (1 epoch) | 8,628 s GPU over 3 attempts | 0.0106 / 0.0119 |

**Dev results (400 cases), used for every choice:**
| Investigator | Laundering kept | False alerts cleared | Balanced acc | Score hidden | Score + reasons hidden |
|---|---|---|---|---|---|
| Rules | .609 | .753 | .681 | - | - |
| Score-only | .587 | .699 | .643 | - | - |
| Llama v3 | .792 | .644 | .718 | .626 | .641 |
| **Llama dropout** | .719 | .753 | **.736** | .662 | .688 |
| Gemma dropout | .633 | .562 | .597 | .615 | .555 |

Paired on dev: dropout vs rules +0.055 [+0.007, +0.102]. Score reliance (AUC of score → SUPPORTED): Llama v3 0.942, dropout 0.915.

**Frozen test (500 cases, run once on Dec 1; `results/final_v3.json`):**

| Metric | Rules | Score-only | Gemma dropout | **Llama dropout (final)** | Llama v3 |
|---|---|---|---|---|---|
| laundering_kept_supported | 0.640 | 0.620 | 0.666 | 0.720 | 0.769 |
| laundering_insufficient | 0.000 | 0.237 | 0.180 | 0.046 | 0.059 |
| laundering_dismissed_not_supported | 0.360 | 0.144 | 0.154 | 0.234 | 0.172 |
| false_positives_cleared | 0.739 | 0.703 | 0.441 | 0.775 | 0.721 |
| false_positives_insufficient | 0.000 | 0.198 | 0.396 | 0.072 | 0.045 |
| false_positives_left_supported | 0.261 | 0.099 | 0.162 | 0.153 | 0.234 |
| precision_supported | 0.896 | 0.956 | 0.935 | 0.943 | 0.920 |
| f1_supported | 0.747 | 0.752 | 0.778 | 0.816 | 0.838 |
| balanced_accuracy | 0.689 [0.643, 0.739] | 0.661 [0.612, 0.706] | 0.554 [0.500, 0.606] | 0.747 [0.702, 0.788] | 0.745 [0.698, 0.792] |
| target_verdict_accuracy | 0.662 | 0.756 | 0.694 | 0.706 | 0.726 |
| pattern_accuracy_when_supported | 0.345 | 0.344 | 0.324 | 0.339 | 0.318 |
| pattern_macro_f1 | 0.194 | 0.192 | 0.171 | 0.206 | 0.202 |
| visible_pattern_accuracy | 0.526 | 0.523 | 0.506 | 0.523 | 0.519 |
| abstention_rate | 0.000 | 0.228 | 0.228 | 0.052 | 0.056 |
| analyst_review_rate | 0.444 | 0.496 | 0.222 | 0.382 | 0.350 |
| citation_validity | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| first_attempt_pass_rate | 1.000 | 0.772 | 0.998 | 0.998 | 1.000 |
| retry_rate | 0.000 | 0.000 | 0.002 | 0.002 | 0.000 |
| failed_verification_rate | 0.000 | 0.228 | 0.000 | 0.000 | 0.000 |
| verifier_warning_rate | 0.000 | 0.250 | 0.004 | 0.028 | 0.056 |
| unparsable_output_rate | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| latency_p50_s | <0.01 | <0.01 | 21.792 | 6.320 | 6.163 |
| latency_p90_s | <0.01 | <0.01 | 27.562 | 8.054 | 7.964 |

Paired balanced-accuracy differences (stratified bootstrap, 2,000 resamples): final − rules **+0.058 [+0.006, +0.107]**;
final − score-only **+0.086 [+0.034, +0.140]**; final − Gemma +0.194 [+0.143, +0.248]; final − Llama v3 +0.003 [−0.026, +0.033] (no difference).

How to read it:
- The final model keeps 72% of laundering, clears 77.5% of false alerts, and its SUPPORTED pile is 94.3% laundering.
- 23.4% of laundering gets NOT_SUPPORTED. Those are never closed automatically: every NOT_SUPPORTED needs analyst review.
- Pattern names are right about a third of the time when SUPPORTED. The verdict is reliable; the typology is a guess, and the app says so.
- Gemma matches the rubric targets well but answers INSUFFICIENT_EVIDENCE far more often, which costs it on the true outcome, and it is about 3× slower.
- All 2,500 reports parsed; citation validity 100%.

## 8. System and serving
- **Serving:** one vLLM server on Modal (L40S) serves two models: `aml` (the final adapter, reports) and `base` (Llama 3.1 8B, Ask answers). It starts on the first request (cold start about 2-3 min), then takes seconds per call, and shuts down after 5 idle minutes. API key in a private env file.
- **Live run seen Dec 3:** one cold-start live report about 160 s in all; Ask answers about 2 s warm.
- **Dashboard (Keith's demo-workflow branch):** React + Vite front end, Python API. Pages: Overview (live prediction stream), Transactions, Network, Model comparison, Reports, Cases.
  - Each case has six tabs: Overview, Normal vs now (11 code checks), Accounts (point-in-time history), Network, Ask, Full report.
  - Decisions: Escalate/SAR, Request KYC, Monitor 7 days, Close.
  - Outcomes view.
- **Ask:** Llama writes each answer from code-picked facts. Every sentence is checked for unknown evidence IDs, accounts not in the case, numbers not in the case and missing citations. Each answer lists its LLM calls (tokens, seconds).
- **Tests:** 146 passed, 1 skipped on Keith's branch (Dec 3).
- **Reproducibility:** tag `final-test-v1`; `data/v3/model_registry.json` (hashes of every model and dataset); `data/v3/final_test_plan.json` (committed before the test run); Drive `DATA298B/v3_final` (adapters, reports, cases, MLflow store, README with checksums); `v3_pipeline_inputs` (4.2 GB); a re-run from Drive files reproduced every metric with 0 differences. MLflow experiments: `aml-investigator-v3`, `aml-investigator-sft`, `aml-investigator-v3-final-test`.
- **GPU cost:** Modal free credits across three workspaces. About  smoke test; about .80 Llama v3; about  Llama dropout; about -25 Gemma; about  frozen test; plus the dev evaluations. Roughly -60 in all. Check the exact total in the Modal billing pages before printing it.
