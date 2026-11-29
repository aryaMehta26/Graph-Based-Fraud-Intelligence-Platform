"""Versioned AML typology knowledge used by retrieval and analyst prompts.

These are structural investigation hypotheses, not labels or proof of laundering.
"""

from pathlib import Path

KNOWLEDGE_VERSION = "aml-typologies-v1"
KNOWLEDGE_FILE = Path(__file__).with_name("knowledge") / "typologies_v1.md"


def load_typology_knowledge() -> str:
    return KNOWLEDGE_FILE.read_text(encoding="utf-8")
