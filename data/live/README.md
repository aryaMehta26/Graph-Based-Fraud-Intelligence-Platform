# Live replay bundle (deployed detection model, M4 pattern-feature XGBoost)

Read by `scripts/live_dashboard_api.py`. Built from the clean chronological split by
`experiments/live_replay/build_live_replay.py` and `build_live_history.py` on the `prajwal/local-setup-and-detection-eval` branch.

| File | Contents |
| --- | --- |
| `replay_v2_leakfree.parquet` | First 200,000 transactions of the clean test period (Sep 15 01:24 - 03:58), display columns, label, and the 52 leak-free features. `amount_bucket` is stored with the training-time codes. |
| `xgboost_v2_leakfree.json` | Deployed pattern-feature XGBoost (M4: tabular + 28 pattern + 13 extra features, scale_pos_weight 10), trimmed to its best early-stopping iteration. |
| `live_model.json` | Feature order, thresholds chosen on validation, full-test metrics, replay-window counts. |
| `history_v2_leakfree.parquet` | Point-in-time history for the Network page and the Gemma case window: every transaction of the 129 alert accounts from Sep 1 up to the last alert (03:51), plus the 50 most recent of each of their 819 counterparties. 36,640 rows, no labels. |
| `history_v2_leakfree.json` | Cutoff, the fully covered alert accounts, counterparty cap. |
| `calibration_v2_leakfree.json` | Isotonic calibration of the deployed model score, fitted on the validation period (apply `numpy.interp(score, x, y)`), with test Brier scores and a reliability table. |

The API filters the history again to each alert's own timestamp, so neither the Network page nor Gemma
sees any transaction after the alert. Degree counts for alert accounts are exact; counterparties are
marked as partial history.

Thresholds (validation period): review 0.773 (F1-optimal), HIGH 0.899 (1,000 alerts/day budget).
Full test period at the review threshold: precision 0.777, recall 0.485, F1 0.597, 637 false positives.
Replay window: 173 laundering transactions, 68 alerts, 53 of them laundering.

The raw score overstates the laundering probability (scale_pos_weight 10; test Brier 0.00137, worse than
the base rate 0.00096). The API adds `calibrated_probability` to every row (test Brier 0.00055) and the
LLM page shows it as the alert's confidence; thresholds stay on the raw score.

Scores computed from this bundle match the evaluation scores exactly; the label is only exposed to the
dashboard's evaluation mode and is stripped before a case is sent to Gemma.
