# Case workflow page: handoff (branch `prajwal/case-workflow`)

A working draft of the dashboard redesign: the analyst works **one alert from the queue to a decision**, and every
finding links back to the evidence it comes from. It is for testing and improving; nothing here is merged into `dev`.
For the overall v3 context and results, read [README.md](README.md) first.

## Why this page exists
The old screens were separate tabs, one per thing we built (detector, graph, LLM v2, LLM v3, comparison). No case ran
through them, and the report mostly restated the detector's SHAP reasons. This page follows how an analyst works:

```
Queue  ─▶  Case (Overview · Normal vs now · Accounts · Network · Ask · Full report)  ─▶  Decision  ─▶  Outcomes
```

| Model or code | Its job on this page |
|---|---|
| M4 XGBoost | Raised the alert (score in the header; SHAP under Full report) |
| Llama 3.1 8B + score-dropout adapter (final model) | The saved report: verdict, cited evidence for/against; sorts the queue |
| Base Llama 3.1 8B (no adapter) | Answers the analyst's questions in the Ask tab, from this case only |
| Code checks (`src/aml/v3/case_view.py`) | Normal vs now, source of funds, round trips, next steps, the one-line story |
| Rules / score-only / Gemma | Baselines and selection, shown in Outcomes |

The final model and the frozen test results are unchanged: everything new is around the model, not in it.

## Run it
```bash
git fetch && git checkout prajwal/case-workflow
# data from Drive DATA298B/v3_final (see REPRODUCE.md, "Dashboard with the saved results")
mkdir -p artifacts/v3/modal/v3/reports && cp $V3/reports/dev/*.jsonl artifacts/v3/modal/v3/reports/
cp -R $V3/cases artifacts/v3/cases
# account view + full source-of-funds check (needs Drive v3_pipeline_inputs copied into the repo, ~5 s)
.venv/bin/python scripts/v3/build_case_accounts.py          # -> artifacts/v3/case_accounts.parquet

V3_ARTIFACTS=$PWD/artifacts/v3 .venv/bin/python scripts/live_dashboard_api.py   # API on :8765
cd frontend && npm install && npm run dev                                         # open #/cases
```
Without a GPU everything works except the **Ask** tab and **Re-run Llama live**. Without `case_accounts.parquet` the
Accounts tab shows an error and source of funds falls back to the 24-hour view in the case evidence.

### Turning on questions and live reports (Modal, optional, costs credits)
One vLLM server on an L40S (about $2/h) serves both models: `aml` (final adapter) and `base`. It starts on the first
request (2-3 min cold start, then 1-5 s per answer) and shuts down after 5 idle minutes.

- **Use the existing server:** ask Prajwal for the URL and key (shared privately, never in GitHub or chat), then start
  the API with
  ```bash
  export V3_API_KEY=<key>
  export V3_CHAT_BACKEND="openai:<url>/v1,model=base"  V3_LLM_BACKEND="openai:<url>/v1,model=aml"
  ```
- **Or deploy on your own Modal account:**
  ```bash
  modal volume put aml-v3 $V3/adapters/llama31-8b-v3-dropout /adapters/llama31-8b-v3-dropout
  modal secret create huggingface HF_TOKEN=<token with the Llama 3.1 licence accepted>
  modal secret create aml-api VLLM_API_KEY=$(openssl rand -hex 24)     # keep the value for V3_API_KEY
  modal deploy gpu/modal_app.py::APP                                   # prints the serve URL
  modal app stop aml-investigator-v3                                   # when done
  ```
  Check that nothing is running with `modal container list`.

## What is where
| File | What it does |
|---|---|
| `frontend/src/pages/CaseWorkflowPage.tsx` | The page: queue, case header with decision, the six tabs, Outcomes |
| `frontend/src/data/v3.ts` | API client and types (bottom of the file) |
| `src/aml/v3/case_view.py` | Code checks: normal vs now (with a severity score), source of funds and round trips, next steps, story, case network, account roles |
| `src/aml/v3/chat.py` | Question prompt (`case-chat-v2`), key facts given to the model, answer checks |
| `src/aml/v3/accounts.py` | Point-in-time account profiles and inflows from `case_accounts.parquet` |
| `src/aml/v3/service.py` | Queue order, case detail, decisions, saved chats, account lookup |
| `scripts/live_dashboard_api.py` | Routes (below) |
| `scripts/v3/build_case_accounts.py` | Builds `case_accounts.parquet`: every account named in a case, no labels |
| `gpu/modal_app.py` (`serve`) | The live vLLM server |

API routes: `GET /api/v3/queue?source=dev|replay`, `GET /api/v3/case?id=`, `GET /api/v3/account?case=&id=`,
`POST /api/v3/ask {case_id, question}`, `POST /api/v3/chat/clear`, `POST /api/v3/decision {case_id, action, note}`,
`POST /api/v3/investigate {case_id, investigator: rules|llm}`, `GET /api/v3/status`.

Saved state (local, under `artifacts/v3/`, not in git): `decisions.json`, `case_files/<case_id>.json` (questions and
answers, an audit trail). Browser: the URL `#/cases/<case>/<tab>/<account>` and the last route and queue filters in
local storage, so leaving the page and coming back returns to the same place.

## How the pieces are checked
- **Point in time:** checks and account profiles use only transactions strictly before the alert time, data from Sep 1.
- **No labels:** nothing on the page reads ground truth, except the "truth" checkbox on dev cases (for testing only).
  Replay (test-period) alerts never show labels.
- **Answers:** every answer is checked for citations of evidence that does not exist, account ids not in the case,
  numbers not found in the case, and missing citations. Warnings show under the answer.
- **Test set:** stays frozen. Do not run anything on `--set test`.

## Known limits and open ideas
- The thresholds for "unusual" in `normal_vs_now` (for example 5+ new recipients, 3x the median) are first guesses.
- The base 8B model answers short factual questions well; open questions ("what would make this legitimate?") can get
  wordy or generic. A larger base model for questions only is one option.
- Network layout crowds when a case has many downstream accounts.
- The sidebar Network and Transactions pages do not share the case context; the Accounts tab covers that need inside
  the case. Decide whether to keep, link or retire them, and the v2 LLM Investigator page.
- Decisions and chats are stored as local files; enough for the demo, not multi-user.
- The plain-language summary from the other dashboard version (not on any branch yet) could merge into Overview.
- Pattern names are the model's guess and right about half the time; the page labels them that way.

Try these cases: `val_T24077669` (18 M payment, possible round trip through 821FBD2C0), `val_T24359506` (cycle back to the
sender), `val_T22326331` (fan-out to 5 new recipients). Use the "truth" checkbox to compare with the labels on dev.
