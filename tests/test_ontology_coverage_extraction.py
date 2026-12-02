from __future__ import annotations

import json

import pytest

from research.ontology_validation import SpanExtraction
from tools.ontology_coverage_extraction import run


class EmptyModel:
    calls = 0

    def verify_identity(self):
        return None

    def request(self, *_args):
        return SpanExtraction(claims=[]), {"recorded": True}


def test_bounded_pass_records_empty_candidates_without_approving(tmp_path):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sources = root / "experiments/EXP-20261129-001-ontology-claim-extraction/sources.json"
    questions = root / "artifacts/ontology-development-evaluation-20261129/questions.json"
    out = tmp_path / "EXP-20261201-099-extraction-test"
    summary = run(sources, questions, out, model=EmptyModel())
    assert summary["sources"] == 24
    assert summary["candidates"] == 0
    assert summary["runtime_eligible"] == 0
    assert (out / "manifest.yaml").exists()
    assert json.loads((out / "raw/failures.json").read_text()) == []
    with pytest.raises(ValueError, match="overwrite"):
        run(sources, questions, out, model=EmptyModel())
