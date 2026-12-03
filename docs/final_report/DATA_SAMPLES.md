# Data samples for Chapter 3 (sections 3.2-3.5)

First rows of each file, from the local copies. In the report keep 5-7 columns per table so it stays readable. No test-set rows are shown.

## 3.2 Raw: `HI-Medium_Trans.csv` (Kaggle, IBM AML HI-Medium), 11 columns
The raw file names the account columns `Account` and `Account.1`.

| Timestamp | From Bank | Account | To Bank | Account.1 | Amount Received | Receiving Currency | Amount Paid | Payment Currency | Payment Format | Is Laundering |
|---|---|---|---|---|---|---|---|---|---|---|
| 2022-09-01 00:00:00 | 291683 | 83F3021F0 | 291683 | 83F3021F0 | 2349.12 | US Dollar | 2349.12 | US Dollar | Reinvestment | 0 |
| 2022-09-01 00:00:00 | 22693 | 82D956CB0 | 22693 | 82D956CB0 | 5.18 | US Dollar | 5.18 | US Dollar | Reinvestment | 0 |
| 2022-09-01 00:00:00 | 216 | 842B97DC0 | 183004 | 84315EEF0 | 2246.17 | Shekel | 2246.17 | Shekel | Cheque | 0 |
| 2022-09-01 00:00:00 | 3124735 | 82D961D90 | 3124735 | 82D961D90 | 23882.86 | US Dollar | 23882.86 | US Dollar | Reinvestment | 0 |
| 2022-09-01 00:00:00 | 260376 | 82D961C50 | 260376 | 82D961C50 | 3474.14 | US Dollar | 3474.14 | US Dollar | Reinvestment | 0 |

## 3.3 Pre-processed: `transactions_clean.parquet` (31,898,238 rows: timestamps parsed, accounts renamed, tabular features added. Self-loops stay here; they are dropped only for the graph, `transactions_graph.parquet`)

| Timestamp | src_acct | dst_acct | Amount Paid | Payment Currency | Payment Format | Is Laundering |
|---|---|---|---|---|---|---|
| 2022-09-01 00:00:00 | 83F3021F0 | 83F3021F0 | 2349.12 | US Dollar | Reinvestment | 0 |
| 2022-09-01 00:00:00 | 82D956CB0 | 82D956CB0 | 5.18 | US Dollar | Reinvestment | 0 |
| 2022-09-01 00:00:00 | 842B97DC0 | 84315EEF0 | 2246.17 | Shekel | Cheque | 0 |
| 2022-09-01 00:00:00 | 82D961D90 | 82D961D90 | 23882.86 | US Dollar | Reinvestment | 0 |
| 2022-09-01 00:00:00 | 82D961C50 | 82D961C50 | 3474.14 | US Dollar | Reinvestment | 0 |

## 3.4 Transformed (a): tabular features used by every detector

| log_amount | hour | dow | is_weekend | is_ACH | is_Wire | is_cross_currency | amount_bucket |
|---|---|---|---|---|---|---|---|
| 7.762221669664279 | 0 | 3 | 0 | 0 | 0 | 0 | 1K-5K |
| 1.8213182714695995 | 0 | 3 | 0 | 0 | 0 | 0 | <100 |
| 7.717426925754323 | 0 | 3 | 0 | 0 | 0 | 0 | 1K-5K |
| 10.08095819598499 | 0 | 3 | 0 | 0 | 0 | 0 | 10K-50K |
| 8.153390044957145 | 0 | 3 | 0 | 0 | 0 | 0 | 1K-5K |

## 3.4 Transformed (b): graph features of M2/M5, `train_graph_enriched.parquet` (training period)
Note: computed on the whole graph (transductive); `community_fraud_rate` uses training labels. Kept for M2/M5 only, never given to the LLM.

| src_out_degree | src_in_degree | dst_in_degree | src_degree_centrality | src_community_size | dst_community_size |
|---|---|---|---|---|---|
| 0 | 4 | 4 | 2.2745728074369254e-06 | 2533 | 2533 |
| 2 | 0 | 0 | 1.1372864037184627e-06 | 1651 | 1651 |
| 30 | 35 | 2 | 3.696180647239089e-05 | 62715 | 62715 |
| 0 | 0 | 0 | 0.0 | 0 | 0 |
| 1 | 0 | 0 | 5.686432018592313e-07 | 82896 | 82896 |

## 3.4 Transformed (c): M4 leak-free pattern features (41 + 11 tabular = 52)
Column groups (`data/live/replay_v2_leakfree.parquet` holds them for the replay): velocity `src_out_cnt_1h, dst_in_cnt_1d, src_out_cnt_7d, src_out_gap`; pass-through `src_in_cnt_1d, src_in_amt_dev_7d`; counterparties `src_distinct_out_new_7d, dst_distinct_in_new_7d`; pair history `pair_prior_cnt, rev_pair_prior_cnt`; cycles `cyc3_cnt, cyc4_cnt`; scatter-gather `gather_cnt, scatter_cnt`; extra `src_age_min, amt_round_1000, src_same_amt_7d, same_bank, from_bank_out_1h`. Every value uses only transactions before the row's timestamp. The replay file is test-period, so no rows are printed.

## 3.5 Prepared (a): one point-in-time case, validation split (`artifacts/v3/cases/val_cases.jsonl`)
Top-level keys: `case_id`, `split`, `as_of`, `alert`, `detector`, `detector_explanation`, `evidence`, `knowledge`, `budget`, `provenance`, `schema_version`. Lists cut to 2 items.

```json
{
 "case_id": "val_T22324756",
 "split": "val",
 "as_of": "2022-09-12T14:20:00",
 "alert": {
  "tx_id": "T22324756",
  "time": "2022-09-12T14:20:00",
  "from_bank": 114352,
  "from_account": "807F25FA0",
  "to_bank": 519,
  "to_account": "80B2E1140",
  "amount_paid": 10946.77,
  "payment_currency": "Euro",
  "amount_received": 10946.77,
  "receiving_currency": "Euro",
  "payment_format": "ACH"
 },
 "detector": {
  "model": "m4_v2_leakfree",
  "score": 0.9704924752054188,
  "threshold": 0.7733604311943054,
  "decision": "SUSPICIOUS",
  "calibrated_probability": 0.966942
 },
 "detector_explanation": [
  {
   "feature": "is_ACH",
   "value": 1,
   "shap": 3.496572,
   "plain": "paid by ACH"
  },
  {
   "feature": "pair_prior_cnt",
   "value": 0,
   "shap": 1.081786,
   "plain": "first payment from the sender to this receiver"
  },
  "..."
 ],
 "evidence": [
  {
   "id": "ev_alert",
   "kind": "alert_transaction",
   "data": {
    "time": "2022-09-12T14:20:00",
    "from_bank": 114352,
    "from_account": "807F25FA0",
    "to_bank": 519,
    "to_account": "80B2E1140",
    "amount_paid": 10946.77,
    "payment_currency": "Euro",
    "amount_received": 10946.77,
    "receiving_currency": "Euro",
    "payment_format": "ACH",
    "self_transfer": false,
    "cross_currency": false
   },
   "as_of": "2022-09-12T14:20:00",
   "tx_ids": [
    "T22324756"
   ],
   "tokens": 72
  },
  {
   "id": "ev_sender_history",
   "kind": "sender_history",
   "data": {
    "account": "807F25FA0",
    "role": "sender",
    "history_starts": "2022-09-01T00:00:00",
    "first_seen": "2022-09-01T00:17:00",
    "sent": {
     "total": 6,
     "last_24h": 1,
     "last_7d": 4,
     "distinct_recipients": 3,
     "self_transfers": 3,
     "last_time": "2022-09-11T14:36:00",
     "formats": {
      "ACH": 4,
      "Reinvestment": 2
     },
     "currencies": {
      "US Dollar": 5,
      "Euro": 1
     }
    },
    "received": {
     "total": 8,
     "last_24h": 0,
     "last_7d": 6,
     "distinct_senders": 5,
     "self_transfers": 3,
     "last_time": "2022-09-11T07:50:00",
     "formats": {
      "ACH": 6,
      "Reinvestment": 2
     },
     "currencies": {
      "US Dollar": 8
     }
    },
    "recent_transactions": [
     {
      "tx_id": "T20847640",
      "time": "2022-09-11T14:36:00",
      "direction": "sent",
      "counterparty": "80E548730",
      "amount": 16645.89,
      "currency": "US Dollar",
      "format": "ACH"
     },
     {
      "tx_id": "T20741298",
      "time": "2022-09-11T11:18:00",
      "direction": "sent",
      "counterparty": "800591B70",
      "amount": 4968.42,
      "currency": "US Dollar",
      "format": "ACH"
     },
     "..."
    ],
    "recent_shown": 10,
    "recent_total": 11
   },
   "as_of": "2022-09-11T14:36:00",
   "tx_ids": [
    "T20847640",
    "T20741298",
    "..."
   ],
   "tokens": 525
  },
  "..."
 ],
 "knowledge": {
  "version": "aml-typologies-v1",
  "text": "# AML typology knowledge v1\n\nThis file is a retrieval aid for investigation prompts. A graph signature is a\nhypothesis that must be corroborated by transaction,..."
 },
 "budget": {
  "max_tokens": 6000,
  "used_tokens": 4317,
  "dropped_ids": []
 },
 "provenance": {
  "case_builder": "case-builder-v3.0",
  "global_row": 22324756,
  "split_row": 881,
  "rule": "evidence strictly before the alert minute",
  "detector_in_sample": false,
  "data_hashes": {
   "train": "sha256:757a759eda82231c3da4754f7246bfccf87c844cef84aed8f00e01859658a483",
   "val": "sha256:acfceb7c26b7185befff6de703cfca0a74b9427755ca303e5078613ce60db057",
   "test": "sha256:48708740f6df7106315712a19ad09e350e5d9d64f6d2c673c4759a43ad75b9cc"
  },
  "recent_n": 10,
  "retrieval": "retrieval-v3.0",
  "retrieval_window_days": 7.0
 },
 "schema_version": "v3.0"
}
```

## 3.5 Prepared (b): one SFT training row, training period (`artifacts/v3/sft/sft_train.jsonl`)

```
[system] You are an anti-money-laundering investigator. An automated detector (M4) raised an alert on one payment. Decide whether the evidence in the case supports the alert.

Rules:
1. Use only the case. Every claim cites the evidence ids it relies on (for example "ev_cycle"). Never cite an id that is not in the case.
2. Every number you write in a claim must appear in the evidence you cite. Do not invent amounts, counts or dates.
3. The detector score and the why_flagged reasons explain why the alert was raised. They are not proof: judge the behaviour shown in the evidence.
4. Verdict:
   - SUPPORTED: the evidence shows a laundering structure or behaviour.
   - NOT_SUPPORTED: the evidence points to ordinary activity (for example an established relationship and no laundering structure).
   - INSUFFICIENT_EVIDENCE: too little history or information to decide; list what is missing.
5. Pattern: one of FAN_IN, FAN_OUT, CYCLE, STACK, SCATTER_GATHER, GATHER_SCATTER, BIPARTITE, RANDOM; EMERGING_UNKNO ...

[user] Case:
{"case_id":"train_T8929648","as_of":"2022-09-04T17:13:00","alert":{"tx_id":"T8929648","time":"2022-09-04T17:13:00","from_bank":15,"from_account":"81C5B2A60","to_bank":266946,"to_account":"81A4AFE20","amount_paid":19082.3,"payment_currency":"Ruble","amount_received":19082.3,"receiving_currency":"Ruble","payment_format":"ACH"},"detector":{"model":"m4_v2_leakfree","score":0.8805124037123182,"threshold":0.7733604311943054,"decision":"SUSPICIOUS","calibrated_probability":0.672897},"why_flagged":[{"feature":"is_ACH","value":1,"shap":3.486735,"plain":"paid by ACH"},{"feature":"pair_prior_cnt","value":0,"shap":0.698971,"plain":"first payment from the sender to this receiver"},{"feature":"src_age_min","value":5322,"shap":0.666249,"plain":"sender first appeared in the data 3.7 days earlier"},{"feature":"dow","value":6,"shap":0.583758,"plain":"sent on a Sunday"},{"feature":"dst_distinct_in_total","value":7,"shap":0.568659,"plain":"receiver has been paid by 7 different accounts before"}],"ev ...

[assistant] {"assessment":{"verdict":"SUPPORTED","pattern":"FAN_IN","risk_level":"HIGH"},"behavioral_explanation":[{"claim":"Account 1004287C8 reaches the receiver through 2 different intermediaries.","evidence_ids":["ev_flow_in"]},{"claim":"Before the alert the sender sent 14 payments to 2 accounts and received 10 payments from 3 accounts.","evidence_ids":["ev_sender_history"]}],"supporting":[{"claim":"Account 1004287C8 reaches the receiver through 2 different intermediaries.","evidence_ids":["ev_flow_in"]},{"claim":"The receiver was paid by 7 different accounts in the previous 7 days.","evidence_ids":["ev_counterparties"]}],"contradicting":[],"missing":[],"recommended_actions":["Escalate: the flow is consistent with many accounts paying one receiver.","Trace the cited accounts and paths before filing a report."]}
```

## 3.5 Prepared (c): case manifest (`artifacts/v3/cases/manifest.json`)

```json
{
 "created_at": "2026-11-29T13:33:57",
 "case_builder": "case-builder-v3.0",
 "detector": "m4_v2_leakfree",
 "threshold": 0.7733604311943054,
 "rule": "evidence strictly before the alert minute",
 "inputs": {
  "train": {
   "path": "/Users/prajwaldambalkar/Developer/personal/Graph-Based-Fraud-Intelligence-Platform/experiments/clean_split/data/processed/split_train.parquet",
   "rows": 22323875,
   "sha256": "sha256:757a759eda82231c3da4754f7246bfccf87c844cef84aed8f00e01859658a483"
  },
  "val": {
   "path": "/Users/prajwaldambalkar/Developer/personal/Graph-Based-Fraud-Intelligence-Platform/experiments/clean_split/data/processed/split_val.parquet",
   "rows": 4783688,
   "sha256": "sha256:acfceb7c26b7185befff6de703cfca0a74b9427755ca303e5078613ce60db057"
  },
  "test": {
   "path": "/Users/prajwaldambalkar/Developer/personal/Graph-Based-Fraud-Intelligence-Platform/experiments/clean_split/data/processed/split_test.parquet",
   "rows": 4783688,
   "sha256": "sha256:48708740f6df7106315712a19ad09e350e5d9d64f6d2c673c4759a43ad75b9cc"
  },
  "model": "sha256:8c9ccec3f855772e35d4b12e99afad4578b44ac669f363bc5e4fa001bffeebb7",
  "patterns": {
   "path": "/Users/prajwaldambalkar/.cache/kagglehub/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml/versions/8/HI-Medium_Patterns.txt",
   "match": {
    "laundering_rows": 31146,
    "matched_rows": 18659,
    "undocumented_rows": 12487,
    "pattern_rows_in_window": 18659,
    "pattern_rows_in_window_unmatched": 0,
    "rows_in_two_attempts": 0,
    "attempts_touching_window": 2721
   }
  }
 },
 "params": {
  "root": "/Users/prajwaldambalkar/Developer/personal/Graph-Based-Fraud-Intelligence-Platform",
  "splits": [
   "val",
   "test",
   "train"
  ],
  "train_sample": 2000,
  "recount_sample": 150,
  "invariance_sample": 100,
  "recent_n": 10,
  "max_tokens": 6000,
  "patterns": "/Users/prajwaldambalkar/.cache/kagglehub/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml/versions/8/HI-Medium_Patterns.txt",
  "out": "/private/tmp/claude-501/-Users-prajwaldambalkar-Developer-personal-Graph-Based-Fraud-Intelligence-Platform/14bac5cb-aa15-4790-9299-1afffd4441a1/scratchpad/main-wt/artifacts/v3/cases",
  "seed": 42
 },
 "outputs": {
  "val": {
   "cases": "val_cases.jsonl",
   "labels": "val_labels.jsonl",
   "cases_sha256": "sha256:f8d0ae951382b3268a418497057e0c3bbef993e28bb436e35ab7c65ab7a5c060"
  },
  "test": {
   "cases": "test_cases.jsonl",
   "labels": "test_labels.jsonl",
   "cases_sha256": "sha256:c8774e50c40b224ebb0f2a4a03ec6ac81b7c9223656e20b6a6406354074c83a6"
  },
  "train": {
   "cases": "train_cases.jsonl",
   "labels": "train_labels.jsonl",
   "cases_sha256": "sha256:60c6421e01d1fa9f3622d77a6e6ad73e18ae1f5b0d25a3207f4915498c26d18b"
  }
 },
 "summary": {
  "val": {
   "alerts_at_threshold": 3523,
   "cases": 3523,
   "laundering": 2883,
   "precision": 0.8183,
   "patterns": {
    "LEGITIMATE": 640,
    "GATHER_SCATTER": 637,
    "SCATTER_GATHER": 582,
    "STACK": 358,
  
```