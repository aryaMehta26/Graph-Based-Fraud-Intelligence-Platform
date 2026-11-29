#!/usr/bin/env python3
"""Audit a Gemma SFT JSONL corpus and its adapter metadata.

This is intentionally offline: it never loads model weights or performs inference.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any


def _assistant_payload(row: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    messages = row.get("messages", [])
    for message in messages:
        if str(message.get("role", "")).lower() != "assistant":
            continue
        content = message.get("content", "")
        try:
            payload = json.loads(content) if isinstance(content, str) else content
        except (TypeError, json.JSONDecodeError) as exc:
            return None, f"assistant JSON parse error: {exc}"
        if not isinstance(payload, dict):
            return None, "assistant content is not a JSON object"
        return payload, None
    return None, "no assistant message found"


def audit_jsonl(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    counts = {key: collections.Counter() for key in ("decision", "risk_level", "confidence", "pattern")}
    parse_errors: list[dict[str, Any]] = []
    rows = 0
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            rows += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                parse_errors.append({"line": line_number, "error": f"row JSON parse error: {exc}"})
                continue
            payload, error = _assistant_payload(row)
            if error:
                parse_errors.append({"line": line_number, "error": error})
                continue
            for field, counter in counts.items():
                value = payload.get(field)
                counter[str(value)] += 1
    return {
        "path": str(path),
        "rows": rows,
        "valid_assistant_reports": rows - len(parse_errors),
        "parse_error_count": len(parse_errors),
        "parse_errors": parse_errors,
        "target_counts": {key: dict(counter) for key, counter in counts.items()},
    }


def audit_metadata(directory: str | Path) -> dict[str, Any]:
    directory = Path(directory)
    output: dict[str, Any] = {"directory": str(directory)}
    for name in ("training_run.json", "adapter_config.json", "training_args.json"):
        path = directory / name
        if path.exists():
            try:
                output[name] = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                output[name] = {"error": str(exc)}
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {"corpus": audit_jsonl(args.jsonl)}
    if args.adapter_dir:
        result["adapter"] = audit_metadata(args.adapter_dir)
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
