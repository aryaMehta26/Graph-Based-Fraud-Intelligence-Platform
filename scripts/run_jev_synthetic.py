"""Run one synthetic Jev connectivity check after explicit approval."""

import json
from pathlib import Path

from src.aml.backends.jev_backend import JevBackend
from src.aml.schemas import InvestigationCase


fixture = Path("tests/fixtures/jev_synthetic_cases.json")
case = InvestigationCase(**json.loads(fixture.read_text())[0])
result = JevBackend().classify_case(case)
print(json.dumps(result, indent=2, default=str))
