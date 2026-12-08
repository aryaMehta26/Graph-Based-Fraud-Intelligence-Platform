"""Small read-only/live bridge for the React DATA 298B dashboard.

The prediction endpoint replays the first transactions of the clean test period
(data/live/replay_v2_leakfree.parquet) and scores them with the deployed pattern-feature XGBoost (M4)
model (leak-free pattern features). The review and HIGH thresholds were chosen on
the validation period and are read from data/live/live_model.json. Network
neighborhoods and the Gemma case window are point in time: they come from
data/live/history_v2_leakfree.parquet (Sep 1 onwards) filtered to the alert's
timestamp, so nothing after the alert is shown or sent to Gemma. The
investigation endpoint loads the existing Gemma adapter lazily and is only
enabled when DATA298B_LIVE_GEMMA=1.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_PATH = Path(os.getenv("DATA298B_LIVE_DATA", str(ROOT / "data/live/replay_v2_leakfree.parquet")))
MODEL_PATH = Path(os.getenv("DATA298B_LIVE_MODEL", str(ROOT / "data/live/xgboost_v2_leakfree.json")))
META_PATH = Path(os.getenv("DATA298B_LIVE_META", str(ROOT / "data/live/live_model.json")))
HISTORY_PATH = Path(os.getenv("DATA298B_LIVE_HISTORY", str(ROOT / "data/live/history_v2_leakfree.parquet")))
CALIBRATION_PATH = Path(os.getenv("DATA298B_LIVE_CALIBRATION", str(ROOT / "data/live/calibration_v2_leakfree.json")))
PORT = int(os.getenv("DATA298B_LIVE_API_PORT", "8765"))
MODEL_ID = os.getenv("DATA298B_GEMMA_MODEL_ID", "google/gemma-4-31B")
ADAPTER_DIR = os.getenv("DATA298B_GEMMA_ADAPTER_DIR", "")
LIVE_GEMMA = os.getenv("DATA298B_LIVE_GEMMA", "0").lower() in {"1", "true", "yes"}
# v3 investigator (case builder + verifier): built cases and saved reports under artifacts/v3
V3_ARTIFACTS = Path(os.getenv("V3_ARTIFACTS", str(ROOT / "artifacts/v3")))

META = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
FEATURES = META.get("features", [])
REVIEW_THRESHOLD = float(META.get("review_threshold", 0.5))
HIGH_THRESHOLD = float(META.get("high_threshold", 0.9))
# Isotonic map fitted on validation: the raw score (trained with scale_pos_weight 10) overstates the
# laundering probability. Thresholds stay on the raw score; the calibrated value is shown as confidence.
CALIBRATION = json.loads(CALIBRATION_PATH.read_text()) if CALIBRATION_PATH.exists() else {}
LABEL = "Is Laundering"
DISPLAY_COLUMNS = ["Timestamp", "src_acct", "dst_acct", "Amount Paid", "Payment Currency", "Payment Format"]
CASE_HISTORY_ROWS = 24  # prior transactions sent to Gemma besides the alert itself
TOTAL_ACCOUNTS = 1758573

_lock = threading.Lock()
_cursor = 0
_alert_cursor = 0
_rows: list[dict] = []
_rows_by_account: dict[str, list[int]] = {}
_graph_cache: dict[tuple, dict] = {}
_history: pd.DataFrame | None = None
_history_by_account: dict[str, list[int]] = {}
_history_complete: set[str] = set()
_v3 = None


def _v3_service():
    """Created on first use; the replay alerts are matched to their prebuilt v3 cases once."""
    global _v3
    if _v3 is None:
        from src.aml.v3.service import V3Service
        service = V3Service(V3_ARTIFACTS, ROOT / "data/v3/eval_sets", history_path=HISTORY_PATH)
        if not _rows:
            _load_replay_rows()
        service.load_replay([row for row in _rows if row.get("investigatable")])
        _v3 = service
    return _v3
_model = None
_gemma_backend = None


def _jsonable(value):
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def _load_replay_rows(limit: int = int(os.getenv("DATA298B_LIVE_ROWS", "200000"))) -> None:
    global _rows
    if _rows or not DATA_PATH.exists():
        return
    columns = list(dict.fromkeys(DISPLAY_COLUMNS + [LABEL] + FEATURES))
    batch = pd.read_parquet(DATA_PATH, columns=columns).iloc[:limit]
    if batch.empty:
        return
    _load_model()
    import xgboost as xgb

    # amount_bucket is stored pre-encoded with the training-time codes.
    matrix = batch[FEATURES].to_numpy("float32")
    probabilities = _model.predict(xgb.DMatrix(matrix, feature_names=FEATURES))
    calibrated = np.interp(probabilities, CALIBRATION["x"], CALIBRATION["y"]) if CALIBRATION else [None] * len(batch)
    why_flagged = _why_flagged(matrix, probabilities)
    stamps = batch["Timestamp"].astype(str).str.replace(":", "").str.replace(" ", "T")
    display = batch[DISPLAY_COLUMNS].assign(Timestamp=batch["Timestamp"].map(lambda t: t.isoformat()))
    for index, (row, stamp, label) in enumerate(zip(display.to_dict("records"), stamps, batch[LABEL])):
        probability = float(probabilities[index])
        payload = {key: _jsonable(value) for key, value in row.items()}
        payload.update({
            "case_id": f"live-{index}-{stamp}",
            "xgboost_score": probability,
            "fraud_probability": probability,
            "calibrated_probability": None if calibrated[index] is None else float(calibrated[index]),
            "risk_level": "HIGH" if probability >= HIGH_THRESHOLD else "MEDIUM" if probability >= REVIEW_THRESHOLD else "LOW",
            "prediction": "SUSPICIOUS" if probability >= REVIEW_THRESHOLD else "LEGITIMATE",
            "review_threshold": REVIEW_THRESHOLD,
            "source": "replayed test transaction",
            "investigatable": probability >= REVIEW_THRESHOLD,
            # Code-computed M4 SHAP reasons (src/aml/v3/why_flagged.py); alerts only.
            "why_flagged": why_flagged.get(index, []),
            # Ground truth is only shown in the dashboard's evaluation mode; the model never sees it.
            LABEL: int(label),
        })
        _rows.append(payload)
        for key in ("src_acct", "dst_acct"):
            _rows_by_account.setdefault(str(payload[key]), []).append(index)


def _why_flagged(matrix: np.ndarray, probabilities: np.ndarray) -> dict[int, list[dict]]:
    """Top-5 M4 SHAP contributions in plain language for every row at or above the review threshold."""
    alerts = np.flatnonzero(probabilities >= REVIEW_THRESHOLD)
    if not len(alerts):
        return {}
    try:
        from dataclasses import asdict

        from src.aml.v3.why_flagged import WhyFlaggedExplainer

        explainer = WhyFlaggedExplainer(_model, FEATURES, REVIEW_THRESHOLD, CALIBRATION or None)
        explanations = explainer.explain(matrix[alerts], top_k=5)
    except Exception as exc:  # the dashboard still works without explanations
        print(f"why_flagged unavailable: {exc}", file=sys.stderr)
        return {}
    return {int(i): [asdict(c) for c in e.contributions] for i, e in zip(alerts, explanations)}


def _load_model():
    global _model
    if _model is not None:
        return
    from xgboost import Booster

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"XGBoost model not found: {MODEL_PATH}")
    _model = Booster()
    _model.load_model(MODEL_PATH)


def _next_predictions(limit: int) -> list[dict]:
    global _cursor
    with _lock:
        _load_replay_rows()
        if not _rows:
            return []
        limit = max(1, min(limit, 50))
        result = [_rows[(_cursor + offset) % len(_rows)] for offset in range(limit)]
        _cursor = (_cursor + limit) % len(_rows)
        return result


def _alerts(limit: int) -> list[dict]:
    """Every transaction in the replay window at or above the review threshold, in time order."""
    with _lock:
        _load_replay_rows()
        flagged = [row for row in _rows if row["investigatable"]]
    return flagged[: max(1, min(limit, 500))]


def _next_alerts(limit: int) -> list[dict]:
    """Return a moving window from the same replay-alert pool used by Cases.

    This is presentation-level replay, not newly generated data: every returned
    row is still one of the 68 scored test-period alerts and maps to a case in
    ``/api/v3/queue?source=replay``.  The cursor only advances for the compact
    Overview stream; full alert-queue requests remain stable.
    """
    global _alert_cursor
    with _lock:
        _load_replay_rows()
        flagged = [row for row in _rows if row["investigatable"]]
        if not flagged:
            return []
        limit = max(1, min(limit, 50))
        if len(flagged) <= limit:
            return flagged[:limit]
        result = [flagged[(_alert_cursor + offset) % len(flagged)] for offset in range(limit)]
        _alert_cursor = (_alert_cursor + limit) % len(flagged)
        return result


def _alerts_with_case_ids(limit: int, rotate: bool = False) -> list[dict]:
    """Return replay alerts with the prebuilt v3 case ID attached.

    Overview and the Cases -> Live replay queue intentionally share this set.
    The v3 service maps the transaction identity (timestamp, sender, receiver,
    amount) to the point-in-time test case so the UI can open the exact case
    without a second fuzzy lookup.
    """
    alerts = _next_alerts(limit) if rotate else _alerts(limit)
    try:
        service = _v3_service()
    except Exception as exc:  # keep the live prediction table usable if v3 artifacts are absent
        print(f"v3 replay case mapping unavailable: {exc}", file=sys.stderr)
        return [dict(row) for row in alerts]
    enriched = []
    for row in alerts:
        item = dict(row)
        case_id = service.replay_case_id(row)
        if case_id:
            item["case_id"] = case_id
            item["source"] = "live replay alert"
        enriched.append(item)
    return enriched


STREAM_LEAD = 20  # ordinary payments shown before each alert; in the full replay it is about 1 alert in 3,000
_stream: list[dict] = []


def _stream_page(pos: int, limit: int) -> dict:
    """Overview stream: real scored replay payments in time order, with the quiet stretches between alerts shortened.
    Stateless: the browser keeps its own position, so several tabs never speed each other up. No labels are sent."""
    global _stream
    if not _stream:
        with _lock:
            _load_replay_rows()
        picked, start = [], 0
        for i, row in enumerate(_rows):
            if row["investigatable"]:
                picked += [x for x in range(start, i)][-STREAM_LEAD:] + [i]
                start = i + 1
        by_index = {id(_rows[i]): item for i, item in zip((i for i in picked if _rows[i]["investigatable"]), _alerts_with_case_ids(500))}
        out = []
        for i in picked:
            item = {k: v for k, v in by_index.get(id(_rows[i]), _rows[i]).items() if k != LABEL}
            if item["investigatable"]:
                try:
                    service = _v3_service()
                    live_id = "live_" + str(item["case_id"])
                    if live_id in service.live_set():
                        item["case_id"] = live_id
                    item["red_checks"] = service.red_checks(live_id)
                except Exception as exc:  # the stream still works without the case files
                    print(f"stream case link unavailable: {exc}", file=sys.stderr)
            out.append(item)
        _stream = out
    pos, limit = max(0, pos), max(1, min(limit, 50))
    return {"items": _stream[pos:pos + limit], "next": min(pos + limit, len(_stream)), "length": len(_stream),
            "alerts_total": sum(1 for x in _stream if x["investigatable"]), "payments_total": len(_rows)}


REPLAY_FIRST_ROW = 27_107_563  # dataset row of replay row 0; matches the known case IDs of all 68 replay alerts


def _other_types(count: int = 80) -> list[dict]:
    """A fixed random sample of real replay payments XGBoost did not flag, so every payment type appears about as often as it
    does in the data. Nothing is altered; labels are not sent. The ID is the payment's real dataset row, as in the case IDs."""
    with _lock:
        _load_replay_rows()
    pool = [(i, r) for i, r in enumerate(_rows) if not r["investigatable"]]
    return [{**{k: v for k, v in r.items() if k != LABEL}, "case_id": f"live_test_T{REPLAY_FIRST_ROW + i}"}
            for i, r in random.Random(298).sample(pool, min(count, len(pool)))]


def _load_history() -> None:
    global _history
    if _history is not None:
        return
    if not HISTORY_PATH.exists():
        _history = pd.DataFrame(columns=DISPLAY_COLUMNS)
        return
    _history = pd.read_parquet(HISTORY_PATH)
    for column in ("src_acct", "dst_acct"):
        for account_id, index in _history.groupby(column).indices.items():
            _history_by_account.setdefault(str(account_id), []).extend(index.tolist())
    for account_id, indices in _history_by_account.items():
        _history_by_account[account_id] = sorted(set(indices))  # a self-transfer matches both columns
    info_path = HISTORY_PATH.with_suffix(".json")
    if info_path.exists():
        _history_complete.update(json.loads(info_path.read_text()).get("alert_accounts", []))


def _account_history(account_id: str, as_of) -> tuple[list[dict], str, bool]:
    """Transactions of one account dated at or before `as_of`, oldest first.

    Returns (rows, source, complete). Accounts in the history bundle come from it; any other
    account falls back to the replay window. `complete` is False when the bundle keeps only the
    most recent transactions of a counterparty, so its degree counts are a lower bound.
    """
    _load_history()
    cutoff = pd.Timestamp(as_of) if as_of else None
    if account_id in _history_by_account:
        frame = _history.iloc[_history_by_account[account_id]]
        if cutoff is not None:
            frame = frame[frame["Timestamp"] <= cutoff]
        rows = [{key: _jsonable(value) for key, value in row.items()} for row in frame[DISPLAY_COLUMNS].to_dict("records")]
        return rows, "point-in-time history (Sep 1 to alert time)", account_id in _history_complete
    _load_replay_rows()
    rows = []
    for i in _rows_by_account.get(account_id, []):
        row = _rows[i]
        if cutoff is None or pd.Timestamp(row["Timestamp"]) <= cutoff:
            rows.append({key: row.get(key) for key in DISPLAY_COLUMNS})
    return rows, "replay window (Sep 15 01:24 onwards)", False


def _degree_stats(account_id: str, rows: list[dict], complete: bool) -> dict:
    out_rows = [row for row in rows if str(row["src_acct"]) == account_id]
    in_rows = [row for row in rows if str(row["dst_acct"]) == account_id]
    counterparties = {str(row["dst_acct"]) for row in out_rows} | {str(row["src_acct"]) for row in in_rows}
    counterparties.discard(account_id)
    return {
        "account_id": account_id,
        "out_degree": len(out_rows),
        "in_degree": len(in_rows),
        "total_degree": len(out_rows) + len(in_rows),
        "unique_counterparties": len(counterparties),
        "unique_receivers": len({str(row["dst_acct"]) for row in out_rows} - {account_id}),
        "unique_senders": len({str(row["src_acct"]) for row in in_rows} - {account_id}),
        "first_seen": rows[0]["Timestamp"] if rows else None,
        "degree_centrality": (len(out_rows) + len(in_rows)) / max(TOTAL_ACCOUNTS - 1, 1),
        "history_complete": complete,
        "community_id": "Unavailable",
        "community_size": 0,
    }


def _graph_neighborhood(account_id: str, limit: int = 100, as_of: str | None = None) -> dict:
    """Point-in-time neighborhood of one account: its transactions dated at or before `as_of`.

    Degrees count every such transaction; the edge list is the most recent `limit` of them.
    Labels are never read.
    """
    account_id = str(account_id)
    key = (account_id, limit, as_of)
    if key in _graph_cache:
        return _graph_cache[key]
    rows, source, complete = _account_history(account_id, as_of)
    edges = [{
        "src_acct": str(row["src_acct"]),
        "dst_acct": str(row["dst_acct"]),
        "timestamp": row["Timestamp"],
        "amount": row["Amount Paid"],
        "currency": row["Payment Currency"],
        "payment_format": row["Payment Format"],
    } for row in reversed(rows[-max(1, min(limit, 200)):])]
    payload = {"account": _degree_stats(account_id, rows, complete), "edges": edges, "source": source, "as_of": as_of}
    _graph_cache[key] = payload
    return payload


def _build_live_case_context(context: dict) -> dict:
    """Turn one replay alert into a bounded, point-in-time investigation case."""
    transactions = context.get("transactions") if isinstance(context.get("transactions"), list) else []
    if not transactions:
        return context
    selected = transactions[0]
    account_ids = {
        str(account.get("account_id"))
        for account in (context.get("accounts") or [])
        if isinstance(account, dict) and account.get("account_id") is not None
    }
    for key in ("src_acct", "dst_acct"):
        if selected.get(key) is not None:
            account_ids.add(str(selected[key]))
    cutoff = selected.get("Timestamp")
    # Prior transactions of the alert's sender and receiver from Sep 1 up to the alert time,
    # most recent first, bounded so the prompt stays near the trained case size.
    by_key, sources = {}, set()
    for account_id in sorted(account_ids):
        rows, source, _ = _account_history(account_id, cutoff)
        sources.add(source)
        for row in rows:
            by_key[tuple(row.get(key) for key in DISPLAY_COLUMNS)] = row
    selected_key = tuple(selected.get(key) for key in DISPLAY_COLUMNS)
    by_key.pop(selected_key, None)
    prior = sorted(by_key.values(), key=lambda row: str(row["Timestamp"]))[-CASE_HISTORY_ROWS:]
    case_transactions = [selected] + prior[::-1]
    case_accounts = set(account_ids)
    for row in case_transactions:
        case_accounts.update({str(row.get("src_acct")), str(row.get("dst_acct"))})
    enriched = dict(context)
    enriched["transactions"] = case_transactions
    enriched["accounts"] = [{"account_id": account_id} for account_id in sorted(case_accounts)]
    graph_stats = dict(context.get("graph_stats") or {})
    # Degree facts are recomputed here at the alert time so they never include later activity,
    # whatever the browser sent.
    sender = str(selected.get("src_acct"))
    sender_rows, _, complete = _account_history(sender, cutoff)
    graph_stats.update({key: value for key, value in _degree_stats(sender, sender_rows, complete).items()
                        if key not in ("account_id", "community_id", "community_size")})
    graph_stats.update({
        "case_window_transactions": len(case_transactions),
        "case_window_accounts": len(case_accounts),
        "case_window_cutoff": _jsonable(selected.get("Timestamp")),
        "case_window_source": " + ".join(sorted(sources)),
    })
    enriched["graph_stats"] = graph_stats
    evidence = [item for item in (enriched.get("retrieved_evidence") or []) if not str(item).startswith("Graph context:")]
    evidence.append(
        f"Graph context at alert time: account {sender} has {graph_stats['out_degree']} outgoing transaction(s) to "
        f"{graph_stats['unique_receivers']} receiver(s) and {graph_stats['in_degree']} incoming from "
        f"{graph_stats['unique_senders']} sender(s) since {graph_stats['first_seen']}."
    )
    evidence.append(
        f"Case window contains {len(case_transactions)} transaction(s) and {len(case_accounts)} account(s) at or before the selected alert timestamp."
    )
    enriched["retrieved_evidence"] = evidence
    return enriched


def _load_gemma_backend():
    global _gemma_backend
    if not LIVE_GEMMA:
        raise RuntimeError("Live Gemma is disabled. Set DATA298B_LIVE_GEMMA=1 before starting the API.")
    if not ADAPTER_DIR or not Path(ADAPTER_DIR).exists():
        raise RuntimeError(f"Gemma adapter path is unavailable: {ADAPTER_DIR or '<empty>'}")
    from src.aml.backend import TransformersBackend

    if _gemma_backend is None:
        _gemma_backend = TransformersBackend(
            MODEL_ID,
            adapter_path=ADAPTER_DIR,
            load_in_4bit=True,
            device_map="auto",
        )
    return _gemma_backend


def _recover_report_from_raw_response(trace: dict) -> tuple[dict, str]:
    """Recover valid JSON when an older AMLAgent parser returns defaults."""
    report = trace.get("report") or {}
    raw = str(trace.get("raw_response") or "")
    if not raw:
        return report, "agent_parser"
    try:
        # Decode the first complete JSON object. Some older model/parser
        # combinations append repeated or malformed text after the valid
        # object; a greedy `{.*}` regex incorrectly rejects that response.
        start = raw.find("{")
        parsed, _ = json.JSONDecoder().raw_decode(raw[start:]) if start >= 0 else (None, 0)
    except (TypeError, ValueError, json.JSONDecodeError):
        parsed = None
    required = {"decision", "pattern", "risk_level", "confidence", "evidence", "recommended_actions", "summary"}
    if isinstance(parsed, dict) and required.issubset(parsed):
        return parsed, "raw_model_json"

    # A truncated response can still contain reliable leading fields. Recover
    # only values explicitly emitted by the model and mark the result partial;
    # never manufacture confidence or evidence.
    def field(pattern: str, default=None):
        match = re.search(pattern, raw, re.S)
        return match.group(1) if match else default

    decision = field(r'"decision"\s*:\s*"([^"]+)"')
    pattern = field(r'"pattern"\s*:\s*"([^"]+)"')
    risk = field(r'"risk_level"\s*:\s*"([^"]+)"')
    confidence_text = field(r'"confidence"\s*:\s*([-+]?\d*\.?\d+)')
    evidence_match = re.search(r'"evidence"\s*:\s*\[(.*?)(?:\]|$)', raw, re.S)
    evidence = []
    if evidence_match:
        for item in re.finditer(r'"((?:\\.|[^"\\])*)"', evidence_match.group(1)):
            try:
                value = json.loads('"' + item.group(1) + '"')
            except json.JSONDecodeError:
                continue
            if value and value not in evidence:
                evidence.append(value)
            if len(evidence) >= 5:
                break
    if decision and pattern and risk and confidence_text and evidence:
        confidence = float(confidence_text)
        return {
            "decision": decision,
            "pattern": pattern,
            "risk_level": risk,
            "confidence": confidence,
            "evidence": evidence,
            "recommended_actions": [],
            "summary": f"Gemma identified a {pattern} pattern with {risk} risk; corroborate the partial report in the network view.",
        }, "raw_model_partial"
    return report, "agent_parser"


def _run_gemma(payload: dict) -> dict:
    import inspect
    from src.aml.agent import AMLAgent
    from src.aml.schemas import InvestigationCase

    backend = _load_gemma_backend()
    case_id = str(payload.get("case_id") or f"live_case_{int(time.time())}")
    context = payload.get("context") if isinstance(payload.get("context"), dict) else payload
    # Replay rows carry the ground-truth label for the dashboard's evaluation mode; Gemma must not see it.
    context = dict(context)
    context["transactions"] = [
        {key: value for key, value in row.items() if key != LABEL} if isinstance(row, dict) else row
        for row in (context.get("transactions") or [])
    ]
    _load_replay_rows()
    context = _build_live_case_context(context)
    case = InvestigationCase(case_id=case_id, context=context, ground_truth={}, split="live")
    trace_dir = Path(os.getenv("DATA298B_GEMMA_TRACE_DIR", str(ROOT / "artifacts/live_gemma_traces")))
    agent = AMLAgent(backend, max_tool_calls=3, artifact_dir=str(trace_dir))
    investigate_kwargs = {
        "model_family": "gemma",
        "variant": "finetuned_live",
        "seed": 42,
        "inference_config": {"max_tokens": 500, "temperature": 0.0},
    }
    # The live branch must work with both the older checked-in agent and the
    # newer agent that supports controlled evidence prefetching.
    if "prefetch_tools" in inspect.signature(agent.investigate).parameters:
        investigate_kwargs["prefetch_tools"] = True
    trace = agent.investigate(case, **investigate_kwargs)
    report, report_source = _recover_report_from_raw_response(trace)
    graph = context.get("graph_stats") if isinstance(context.get("graph_stats"), dict) else {}
    transactions = context.get("transactions") if isinstance(context.get("transactions"), list) else []
    selected = transactions[0] if transactions and isinstance(transactions[0], dict) else {}
    score = float(context.get("xgboost_score", context.get("fraud_probability", graph.get("xgboost_score", selected.get("xgboost_score", 0)))) or 0)
    calibrated = selected.get("calibrated_probability")
    if calibrated is None and CALIBRATION:
        calibrated = float(np.interp(score, CALIBRATION["x"], CALIBRATION["y"]))
    score_text = f"a fraud score of {score:.3f}" + (f" (calibrated laundering probability {float(calibrated):.0%})" if calibrated is not None else "")
    accounts = context.get("accounts") if isinstance(context.get("accounts"), list) else []
    report_is_valid = report_source in {"raw_model_json", "raw_model_partial"}
    pattern = str(report.get("pattern") or "EMERGING_UNKNOWN")
    risk = str(report.get("risk_level") or "MEDIUM")
    if report_is_valid:
        rationale = (
            f"The transaction was escalated because the frozen XGBoost fraud score was {score:.3f}, "
            f"above the live review threshold of {REVIEW_THRESHOLD:.3f} (chosen on validation). "
            f"Gemma classified the grounded case as {pattern} with {risk} risk "
            f"using {len(transactions)} observed transaction(s), {len(accounts)} account(s), and the retrieved graph context. "
            "The pattern is an investigation hypothesis that should be corroborated in the linked network view; "
            "activity before the alert is not, by itself, proof of coordinated fraud."
        )
    else:
        rationale = (
            f"The transaction was escalated because the frozen XGBoost fraud score was {score:.3f}, "
            f"above the live review threshold of {REVIEW_THRESHOLD:.3f} (chosen on validation). Gemma did not return a valid structured report "
            "for this request, so no Gemma pattern, confidence, or narrative is being asserted. "
            "Review the transaction window and network evidence before making a disposition."
        )
    report["rationale"] = rationale
    # Fan-out / fan-in is about distinct counterparties before the alert, not transaction counts
    # (repeated payments from one sender are not a fan-in).
    receivers = int(graph.get("unique_receivers", graph.get("out_degree", 0)) or 0)
    senders = int(graph.get("unique_senders", graph.get("in_degree", 0)) or 0)
    structural_check = "insufficient"
    if pattern == "FAN_OUT" and receivers >= 3 and receivers > senders:
        structural_check = "supports"
        structural_reason = (
            f"Before the alert the sender paid {receivers} distinct receivers and was paid by {senders} distinct sender(s), "
            "so funds are moving outward to multiple counterparties; this supports Gemma's FAN_OUT hypothesis."
        )
    elif pattern == "FAN_IN" and senders >= 3 and senders > receivers:
        structural_check = "supports"
        structural_reason = (
            f"Before the alert the sender was paid by {senders} distinct senders and paid {receivers} distinct receiver(s), "
            "so funds are concentrating into one account; this supports Gemma's FAN_IN hypothesis."
        )
    elif pattern == "FAN_OUT" and senders > receivers:
        structural_check = "contradicts"
        structural_reason = (
            f"Before the alert the sender was paid by {senders} distinct senders but paid only {receivers} distinct receiver(s), "
            "which is more consistent with inbound concentration than FAN_OUT; the graph evidence does not support Gemma's FAN_OUT prediction."
        )
    elif pattern == "FAN_IN" and receivers > senders:
        structural_check = "contradicts"
        structural_reason = (
            f"Before the alert the sender paid {receivers} distinct receivers but was paid by only {senders} distinct sender(s), "
            "which is more consistent with outward distribution than FAN_IN; the graph evidence does not support Gemma's FAN_IN prediction."
        )
    else:
        structural_reason = (
            f"Before the alert the sender paid {receivers} distinct receiver(s) and was paid by {senders} distinct sender(s); "
            f"the available topology is not sufficient to confirm Gemma's {pattern} prediction."
        )
    if report_is_valid:
        rationale_points = [
            f"XGBoost escalated the alert with {score_text}, above the {REVIEW_THRESHOLD:.3f} review threshold.",
            structural_reason,
            f"Gemma classified the grounded case as {pattern} with {risk} risk using {len(transactions)} transaction(s) across {len(accounts)} account(s).",
            "This is an investigation hypothesis, not proof of fraud; corroborate it in the network view and transaction history.",
        ]
    else:
        rationale_points = [
            f"XGBoost escalated the alert with {score_text}, above the {REVIEW_THRESHOLD:.3f} review threshold.",
            structural_reason.replace(f"Gemma's {pattern} prediction", "a specific Gemma pattern prediction"),
            f"The grounded live window contains {len(transactions)} transaction(s) across {len(accounts)} account(s); inspect the linked network and transaction history.",
            "Gemma did not return a valid structured report for this request, so its pattern and confidence are unavailable.",
        ]
    report["rationale_points"] = rationale_points
    report["structural_check"] = structural_check if report_is_valid else "unavailable"
    report["calibrated_probability"] = calibrated
    return {
        "report": report,
        "latency_seconds": trace.get("latency_seconds", 0),
        "case_id": case_id,
        "report_source": report_source,
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, payload: dict, status: int = 200):
        body = json.dumps(payload, default=str).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):  # noqa: N802
        self._send({"ok": True})

    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/live/status":
            self._send({
                "status": "online",
                "data_available": DATA_PATH.exists(),
                "model_available": MODEL_PATH.exists(),
                "replay_rows_loaded": len(_rows),
                "model": META.get("model", MODEL_PATH.stem),
                "review_threshold": REVIEW_THRESHOLD,
                "high_threshold": HIGH_THRESHOLD,
                "gemma_enabled": LIVE_GEMMA,
                "gemma_loaded": _gemma_backend is not None,
            })
            return
        if parsed.path == "/api/live/warmup":
            try:
                _load_gemma_backend()
                self._send({"status": "ready", "gemma_loaded": True})
            except Exception as exc:
                self._send({"error": str(exc), "gemma_loaded": False}, 500)
            return
        if parsed.path == "/api/live/predictions":
            try:
                limit = int(parse_qs(parsed.query).get("limit", ["8"])[0])
                self._send({"items": _next_predictions(limit)})
            except Exception as exc:
                self._send({"error": str(exc)}, 500)
            return
        if parsed.path == "/api/live/other-types":
            self._send({"items": _other_types()})
            return
        if parsed.path == "/api/live/stream":
            try:
                query = parse_qs(parsed.query)
                self._send(_stream_page(int(query.get("pos", ["0"])[0]), int(query.get("limit", ["4"])[0])))
            except Exception as exc:
                self._send({"error": str(exc)}, 500)
            return
        if parsed.path == "/api/live/alerts":
            try:
                limit = int(parse_qs(parsed.query).get("limit", ["100"])[0])
                stream = parse_qs(parsed.query).get("stream", ["0"])[0] == "1"
                self._send({"items": _alerts_with_case_ids(limit, rotate=stream), "review_threshold": REVIEW_THRESHOLD, "stream": stream})
            except Exception as exc:
                self._send({"error": str(exc)}, 500)
            return
        if parsed.path == "/api/live/model":
            self._send({**META, "calibration": {k: v for k, v in CALIBRATION.items() if k not in ("x", "y")}})
            return
        if parsed.path.startswith("/api/v3/"):
            try:
                query = parse_qs(parsed.query)
                service = _v3_service()
                if parsed.path == "/api/v3/status":
                    self._send(service.status())
                elif parsed.path == "/api/v3/cases":
                    self._send({"items": service.list_cases(query.get("source", ["dev"])[0])})
                elif parsed.path == "/api/v3/queue":
                    self._send({"items": service.queue(query.get("source", ["dev"])[0])})
                elif parsed.path == "/api/v3/case":
                    self._send(service.case_detail(query["id"][0]))
                elif parsed.path == "/api/v3/account":
                    self._send(service.account(query["case"][0], query["id"][0]))
                elif parsed.path == "/api/v3/lookup":  # replay alert -> v3 case id
                    alert = {k: query.get(k, [""])[0] for k in ("Timestamp", "src_acct", "dst_acct")}
                    alert["Amount Paid"] = float(query.get("amount", ["0"])[0])
                    self._send({"case_id": service.replay_case_id(alert)})
                else:
                    self._send({"error": "not_found"}, 404)
            except KeyError as exc:
                self._send({"error": str(exc)}, 404)
            except Exception as exc:
                self._send({"error": str(exc)}, 500)
            return
        if parsed.path.startswith("/api/graph/"):
            try:
                account_id = parsed.path.rsplit("/", 1)[-1]
                query = parse_qs(parsed.query)
                limit = int(query.get("limit", ["100"])[0])
                self._send(_graph_neighborhood(account_id, limit, query.get("as_of", [None])[0]))
            except Exception as exc:
                self._send({"error": str(exc)}, 500)
            return
        self._send({"error": "not_found"}, 404)

    def do_POST(self):  # noqa: N802
        if self.path in ("/api/v3/investigate", "/api/v3/ask", "/api/v3/decision", "/api/v3/chat/clear"):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or "{}")
                service = _v3_service()
                if self.path == "/api/v3/ask":
                    self._send(service.ask(payload["case_id"], payload["question"], payload.get("history")))
                elif self.path == "/api/v3/chat/clear":
                    self._send(service.clear_chat(payload["case_id"]))
                elif self.path == "/api/v3/decision":
                    self._send(service.decide(payload["case_id"], payload["action"], payload.get("note", "")))
                else:
                    self._send(service.investigate(payload["case_id"], payload.get("investigator", "rules")))
            except KeyError as exc:
                self._send({"error": str(exc)}, 404)
            except RuntimeError as exc:
                self._send({"error": str(exc)}, 503)
            except Exception as exc:
                self._send({"error": str(exc)}, 500)
            return
        if self.path != "/api/live/investigate":
            self._send({"error": "not_found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or "{}")
            self._send(_run_gemma(payload))
        except Exception as exc:
            self._send({"error": str(exc)}, 500)


def main():
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"Live dashboard API listening on 0.0.0.0:{PORT}", flush=True)
    print(f"Replay source: {DATA_PATH}", flush=True)
    print(f"Model: {MODEL_PATH.name}  review threshold {REVIEW_THRESHOLD:.4f}  HIGH threshold {HIGH_THRESHOLD:.4f}", flush=True)
    print(f"Calibration: {CALIBRATION_PATH.name if CALIBRATION else 'missing (confidence shows the raw score)'}", flush=True)
    _load_replay_rows()  # score the replay window once at startup so the first request is instant
    _load_history()
    print(f"Network and case history: {HISTORY_PATH} ({len(_history):,} rows, point in time)", flush=True)
    print(f"Replay rows scored: {len(_rows):,} ({sum(row['investigatable'] for row in _rows):,} alerts)", flush=True)
    print(f"Live Gemma enabled: {LIVE_GEMMA}", flush=True)
    if V3_ARTIFACTS.exists():
        service = _v3_service()
        print(f"v3 investigator: {len(service.list_cases('dev'))} dev cases, {service.status()['replay_cases']} replay cases, "
              f"LLM endpoint {'on' if service.status()['llm_enabled'] else 'off'}", flush=True)
    else:
        print(f"v3 investigator: {V3_ARTIFACTS} not found (run scripts/v3/build_cases.py)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
