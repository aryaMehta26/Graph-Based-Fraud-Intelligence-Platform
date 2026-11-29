# DATA 298B Post-Demo Improvements

Date: 2026-10-26  
Branch: `feature/298b-backend`

This is the consolidated repository audit and implementation roadmap. The audit did not retrain models, rerun expensive inference, upload artifacts, modify Neo4j, or change the dashboard.

## Current verified system

The repository implements:

`transactions -> XGBoost -> graph/community features -> deterministic retrieval -> fine-tuned LLM -> guarded report -> dashboard`

Evidence:

- XGBoost baseline: `src/models/06_train_xgboost_baseline.py:64-93`.
- Graph-enhanced XGBoost: `src/models/07_train_graph_enhanced_model.py:96-134`.
- Leiden communities: `src/models/04b_louvain_communities.py:24-39,83-91`.
- QLoRA: `src/training/qlora_sft.py:28-78`.
- Agent tools: `src/aml/tools.py:8-43` and `src/aml/agent.py`.
- Report guardrails: `src/aml/report_guardrails.py`.
- Evaluation: `src/evaluation/metrics.py` and `src/evaluation/benchmark_runner.py`.
- Four-model integrated notebook: `notebooks/298B_LLM_Integrated_Four_Model_Final_Colab.ipynb`.

## Verified benchmark results

Source: `artifacts/final_benchmark/final_metrics_manifest.json`.

- Dataset: 31,898,238 transactions, 1,758,573 accounts, 35,230 fraud transactions, 66,227 Leiden communities.
- Detection baseline: PR-AUC 0.304311, ROC-AUC 0.944734.
- Graph-enhanced detection: PR-AUC 0.461665, ROC-AUC 0.984645.
- LLM benchmark: 50 cases, 40 suspicious and 10 legitimate.
- Gemma: binary F1 0.963855, specificity 0.70, pattern Macro-F1 0.225210, average latency 97.49147 seconds.
- Unseen Gemma validation: 10 cases, 5 suspicious and 5 legitimate; guarded recall 1.0, guarded specificity 0.6, 2 false positives. Source: `artifacts/final_benchmark/posthoc_audit/metrics_guarded.json`.

The benchmark is not prevalence-matched. The integrated notebook intentionally selects 10 legitimate cases and 40 suspicious cases, with five suspicious examples per pattern where available: `notebooks/298B_LLM_Integrated_Four_Model_Final_Colab.ipynb` cells 1 and 5. F1 and specificity are useful for controlled comparison, but not population-level fraud-rate estimates.

## Training audit

QLoRA uses 4-bit NF4 quantization, bfloat16 compute, double quantization, LoRA rank 16, alpha 32, dropout 0.05, all-linear targets, batch size 1, gradient accumulation 8, seed 42, and step checkpoints: `src/training/qlora_sft.py:41,69-77`.

The notebooks define 100-case/75-step pilots and 1,000-step full runs, storing adapters under Drive: `notebooks/298B_LLM_Training_Colab.ipynb` cells 1 and 9-13; grounded training follows the same structure in `notebooks/298B_LLM_Training_Colab_Grounded.ipynb`.

The adapter weights and Drive-side `loss_history.json` files are not in this checkout. Therefore final train loss, validation loss, exact full-run completion, GPU cost, and checkpoint selection cannot be independently verified here. No class weighting or validation-loss early stopping is defined in the QLoRA entry point.

## Imbalance and overfitting

The dataset is approximately 0.110% fraud, or about 904 legitimate transactions per fraud transaction. Both XGBoost stages use `scale_pos_weight=904`, PR-AUC, chronological splits, and threshold 0.30: `src/models/06_train_xgboost_baseline.py:76-93` and `src/models/07_train_graph_enhanced_model.py:119-134`.

The LLM comparison uses one shared held-out set and temperature 0.0: `notebooks/298B_LLM_Integrated_Four_Model_Final_Colab.ipynb` cells 1 and 5-8. Gemma receives a separate 10-case validation run in `notebooks/298B_Final_Gemma_Validation.ipynb`. This is useful separation, but the small validation set and unavailable loss curves do not support a strong no-overfitting claim.

## Pattern errors

Pattern Macro-F1 is low: Ministral 0.206310, Phi-4 0.127969, Qwen 0.191046, Gemma 0.225210. Post-hoc pattern accuracy is 0.22, 0.20, 0.24, and 0.32 respectively: `artifacts/final_benchmark/posthoc_audit/audit_summary.json`.

The likely causes are five examples per suspicious pattern, overlapping topology semantics, limited retrieval context, and guardrails that can replace unsupported FAN_IN/FAN_OUT predictions with NONE. The unseen Gemma artifact reports pattern Macro-F1 0.20: `artifacts/final_benchmark/posthoc_audit/metrics_guarded.json`.

Presentation wording should be: “The LLM is strongest on suspicious-versus-legitimate decision support. Pattern classification remains a research limitation.”

## Faithfulness discrepancy

There are three materially different checks:

1. `src/evaluation/metrics.py:22-25` uses exact lower-case evidence-string containment and reports zero support for several integrated runs.
2. `scripts/recompute_298b_metrics.py:30-71` uses anchors and token overlap, allowing partial support.
3. `scripts/audit_saved_integrated_traces.py:63-101` uses identifiers, numeric values, derived amounts, and lexical overlap on saved traces.

The post-hoc summaries report supported-claim rates of 0.5047, 0.4093, 0.6379, and 0.5418 for Ministral, Phi-4, Qwen, and Gemma respectively, while the default benchmark metrics can report zero because its exact-string rule is stricter. These are different measurements, not interchangeable corrections. The original benchmark must remain unchanged; improved evaluation must be saved separately.

The final integrated benchmark also has `generation: {"status": "no reference reports"}` from `src/evaluation/benchmark_runner.py:10-12`, so BLEU/ROUGE/BERTScore are not verified for that benchmark.

## Confidence behavior

The 0.5 cap is applied in `src/aml/report_guardrails.py` inside `apply_report_guardrails`, only when the report is SUSPICIOUS and neither structural topology nor XGBoost score supports that decision. The same branch adds `suspicious_decision_without_structural_or_xgboost_signal`.

This is a safety cap, not calibration. Separately, `src/aml/dataset.py` around lines 128-141 contains heuristic fallback confidence values of 0.85 and 0.75. The evaluator does not calculate ECE, Brier score, or reliability curves. Future work should separate raw model confidence, guardrail-adjusted confidence, and calibrated risk score.

## Knowledge graph usage

The graph is an account-to-account transaction graph. All splits provide topology without labels; training labels alone compute community fraud rates: `src/models/04b_louvain_communities.py:24-39`. The graph-enhanced model adds 12 degree/centrality/community features to 11 tabular features and excludes high-cardinality `community_id`: `src/models/07_train_graph_enhanced_model.py:96-117`.

The LLM uses three deterministic tools—transaction, graph, and community lookup—rather than unconstrained direct Neo4j access: `src/aml/tools.py:8-43`. The integrated notebook uses the same retrieval set for every model, enabling a controlled comparison but not a free-form multi-hop-agent benchmark: `notebooks/298B_LLM_Integrated_Four_Model_Final_Colab.ipynb` cell 6.

## Lifecycle gaps

The current lifecycle is represented by scripts, notebooks, frozen manifests, and dashboard JSON snapshots. It does not yet evidence an immutable model registry, automatic promotion/rollback gates, scheduled drift monitoring, or one generated source of truth for all dashboard metrics. Relevant artifacts are `artifacts/final_benchmark/final_metrics_manifest.json`, `artifacts/final_benchmark/selected_model.json`, `frontend/src/data/data298b.json`, and `frontend/src/data/dashboard.json`.

## Prioritized roadmap

| Priority | Improvement | Effort | Cost | Value | Dependencies | Risk |
|---|---|---:|---:|---|---|---|
| P0 | Reconcile raw traces, post-hoc metrics, and dashboard snapshots | 1–2 days | None | High reproducibility | Drive artifacts and schema decision | Overwriting historical results |
| P0 | Export adapter manifests and loss curves | 0.5–1 day | None | High training credibility | Drive access | Incomplete metadata |
| P0 | Add prevalence-matched chronological evaluation | 1–2 days | GPU inference | High operational value | Held-out labels | Leakage/selection bias |
| P1 | Typed claim-level faithfulness checks plus human review sample | 2–4 days | Low/medium | High trust value | Trace schema | False lexical support |
| P1 | Calibration metrics and reliability plots | 1–2 days | Low | High analyst value | Validation scores | Treating self-confidence as probability |
| P1 | Per-pattern confusion/error report | 1 day | None | High research value | Saved predictions | Small class support |
| P1 | Temporal and payment-pattern retrieval tools | 2–4 days | Low | Medium/high agent value | Tool schema | More latency |
| P2 | Model registry, promotion manifest, rollback metadata | 2–4 days | None | High maintainability | Lifecycle contract | Process overhead |
| P2 | Drift monitoring for fraud rate, amounts, formats, graph degree, communities | 3–5 days | Low | High production value | Scheduled data | Alert fatigue |

## Recommendation

For the demo, keep the current system as a transparent research prototype. The highest-value next step is evaluation provenance: join trace IDs, adapter metadata, metrics, and dashboard snapshots under one manifest. Do not change the trained models or original benchmark values while improving measurement quality.
