import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("audit", ROOT / "scripts/check_gemma_training_artifacts.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_audit_finds_assistant_by_role_and_counts(tmp_path):
    path = tmp_path / "train.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": "case"}, {"role": "assistant", "content": json.dumps({"decision": "SUSPICIOUS", "risk_level": "HIGH", "confidence": 0.85, "pattern": "FAN_OUT"})}]},
        {"messages": [{"role": "assistant", "content": "not json"}]},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    result = audit.audit_jsonl(path)
    assert result["rows"] == 2
    assert result["valid_assistant_reports"] == 1
    assert result["parse_error_count"] == 1
    assert result["target_counts"]["decision"] == {"SUSPICIOUS": 1}

