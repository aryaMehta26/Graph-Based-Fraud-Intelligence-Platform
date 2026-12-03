# Requirements (R1-R10) and grader feedback, with the evidence for each

The final presentation must show that the feedback from both demos and both workbooks was addressed (Canvas announcement,
Nov 16). Put Table A in 1.2 (targets) and again in 6.2 or 6.3 (met / not met). Put Table B in 6.2 or as a short appendix
table, and refer to it from the Introduction. Be honest where something is not met: say by how much, and why.

## Table A. Measurable requirements vs the frozen test (final model = Llama 3.1 8B + score-dropout adapter)
| ID | Requirement | Target | Result | Status |
|---|---|---|---|---|
| R1 | Detector PR-AUC on the clean test split | ≥ 0.55 | 0.563 (M4) | Met |
| R2 | False alerts cleared by the investigator | ≥ 30% | 77.5% (86 of 111) | Met |
| R3 | Laundering alerts wrongly cleared (NOT_SUPPORTED) | ≤ 5% | 23.4% | **Not met.** Mitigation: NOT_SUPPORTED never closes an alert; every one needs analyst review |
| R4 | Pattern macro-F1 above the rules baseline | above rules | 0.206 vs rules 0.194 | Met, but barely; the typology stays a guess. (The most-common-pattern baseline in the old plan was not computed.) |
| R5 | Valid, schema-compliant JSON | 100% | 100% (0 unparsable of 500) | Met (v2: 84%) |
| R6 | Investigator latency, p90 (warm) | ≤ 120 s | 8.1 s (p50 6.3 s) | Met (v2: 142.8 s). Cold start of the GPU, about 2-3 min, is reported separately |
| R7 | Citation validity | ≥ 95% | 100% | Met |
| R8 | App available without any personal session | always-on URL | Local dashboard + Modal endpoint that scales to zero | **Partly met.** No Colab or ngrok any more; an always-on public URL (HF Space, #52) was not built |
| R9 | Analyst decisions stored with time and model version | 100% | Stored on the server in local files (decision, note, time; questions and answers per case) | Partly met: not multi-user, no database (#53 not built) |
| R10 | Every reported number reproducible from a tagged commit + manifest | 100% | Tag `final-test-v1`, model registry with hashes; re-run from Drive gave 0 differences | Met |

Hosting statement for 5.1 (fixes the WB2 comment): "Models are served from a private, API-key-protected vLLM
endpoint on Modal that we deploy and control. No model runs on Colab or through ngrok. A fully on-premise
deployment inside an institution is future work."

## Table B. Grader comments and how they were addressed
| Where | Comment (short) | What we did | Evidence (fact sheet section / figure) |
|---|---|---|---|
| Demo 1 | Show the data imbalance correctly | Log-scale imbalance chart; 0.11%, 1 in 904; per-split counts | WB2 Fig 4.1, fact sheet §2-3 |
| Demo 1 | Report macro F1, macro recall, class-specific metrics | Laundering-class and macro P/R/F1 for every detector; per-typology recall | WB2 Table 4.8 / 6.1, fact sheet §4 |
| Demo 1 | Use high-contrast, legible charts | Light theme, large fonts, values on bars | all new figures in `figures/` |
| WB1 overall | Improve metrics; handle class imbalance; check overfitting; try custom loss | F1 0.27 → 0.60 (M4); class-weight sweep; train/val/test PR-AUC. Focal loss not tried: future work | fact sheet §4 |
| WB1 4.1 | Give a gist of the data; formulas corrupted | Data paragraph and Table 4.1; formulas as images | WB2 4.1.1 |
| WB1 4.4 | Macro P/R; per-pattern P/R/F1 | Done for detection and the LLM | WB2 4.4 / 6.1.3 |
| WB1 5.2 | Do not rely on Google Drive for checkpoints and metrics | MLflow tracking; model registry with hashes; Modal volumes; Drive is only the shared copy for the class | fact sheet §8 |
| WB1 5.3 | Keep the system up to date; why cap confidence at 0.5 | Lifecycle design (retrain, MLflow promotion gate, drift monitors); the 0.5 cap replaced by isotonic calibration | WB2 5.3.2-5.3.3 |
| WB2 4.1 | How would it find unseen laundering patterns? | Measured: 80.4% recall on documented schemes vs 0.3% on undocumented rows. The LLM's INSUFFICIENT_EVIDENCE answer and the code checks flag cases with no known structure. An anomaly detector is future work | fact sheet §4; 7.5 |
| WB2 4.2 | Version-pinned checkpoints, reproducible configs linked to experiments | `model_registry.json` (hashes), `final_test_plan.json`, MLflow run IDs, tags `test-set-v1` / `final-test-v1`, REPRODUCE.md | fact sheet §8 |
| WB2 4.3 | M2/M5 use test-period graph edges; does the LLM add value over deterministic network checks? | M4 (point-in-time) is the deployed model; M5 is shown only as an upper bound. Rules investigator (deterministic network checks) and score-only baselines added: the final LLM beats rules by +0.058 and score-only by +0.086 balanced accuracy (both CIs above 0) | fact sheet §7, F1, F3 |
| WB2 4.4 | Benchmark 40/10 and unlike live alerts; add held-out realistic cases, legitimate look-alikes, independent evidence checks | Dev 400 and frozen test 500 drawn from real M4 alerts (78-82% laundering, like live); 1,000 legitimate look-alikes in training; a verifier checks every citation and number independently of the model | fact sheet §7, F5 |
| WB2 4.5 | 0/15 false positives cleared, 11.3% typology, 57/68 complete JSON | 77.5% of false alerts cleared, 100% valid JSON; typology still weak (34% when SUPPORTED) and reported as such | fact sheet §6-7, F2, F6 |
| WB2 5.1 | "Hosted inside the institution" marked done while on Colab/ngrok; add measurable requirements | Hosting corrected (statement above); R1-R10 with numeric targets | Table A |
| WB2 5.2 / App A | Persistent, secure deployment; decisions in browser storage; durable audit log; e2e/failure tests | Decisions and Q&A stored server-side with time; API-key endpoint; 146 automated tests; verifier fallback to rules on model failure. No database or multi-user audit log (limitation) | fact sheet §8, Table A R9 |
| WB2 5.4 | Re-register trimmed boosters in MLflow, pin versions | Registry file with hashes; MLflow on DagsHub (#58) not done | fact sheet §8 |
| WB2 6.1 | Validate on realistic alert distributions; improve legitimate-case classification, typology, evidence validation | Same as 4.4 / 4.5 | §7 |
| WB2 6.2 | Quantify the synthetic-data shortcut, undocumented-pattern blindness, generalization | Score-shortcut test (score hidden: Llama v3 drops 0.718 → 0.626) led to score dropout; undocumented recall 0.3%; dev vs test agree (0.736 vs 0.747) | F3, F4 |
| WB2 6.3 | p90 142.8 s vs 120 s; 11/68 incomplete JSON; test the whole system | p90 8.1 s; 0 unparsable; tests for the service, verifier, retries and fallbacks | Table A R5, R6 |
| Demo 2 | Implement GraphRAG; speculative decoding for latency | GraphRAG-style retrieval: point-in-time evidence items (11 per case) pulled from the transaction graph under a token budget (#41). Latency fixed by vLLM with constrained JSON decoding instead of speculative decoding | 4.1 / 5.3 |
| Demo 2 | Inconsistent metrics in the slides (M1 row, Llama/Qwen base) | One fact sheet for all numbers | this folder |

## Table C. Graded reporting errors to fix (#60)
1. WB2 Fig 4.9 overcounts the highlighted pattern features. Recount, or say "8 of the next 11 features" only after checking the chart.
2. WB2 Fig 6.3 says train is not above validation. For M5, train 0.640 is above validation 0.639. State it correctly.
3. Latency mixed p95 and p90. Use p90 everywhere (and p50 where useful).
4. Demo 2 deck: the M1 row and the Llama/Qwen base numbers were inconsistent. Use fact sheet §4 and §7.
5. The 298A report numbers (PR-AUC 0.462, recall 99.2%, 66,740 communities, "self-loops removed in cleaning") are superseded. Do not reuse them.
