from __future__ import annotations

import pytest

from tools.evaluate_five_methods import METHODS
from tools.score_five_methods import _validate_verdict, summarize


def test_provisional_summary_preserves_failures_refusals_and_na():
    questions = [{"id": "q1", "answerability": "answerable", "ontology_coverage": "sufficient"},
                 {"id": "q2", "answerability": "unknown", "ontology_coverage": "insufficient"}]
    rows = []
    for q in questions:
        for method in METHODS:
            status = "complete" if q["id"] == "q1" else "insufficient_evidence"
            rows.append({"question_id": q["id"], "method": method, "outcome": status,
                         "source_count": 1 if method in {"personarag", "model_f", "ontology_rag"} else 0,
                         "verdict": {"correctness": "partial", "factual_claims": [{"text": "claim", "support": "supported"}],
                                     "citations": [], "reason": "partially correct"} if status == "complete" else None})
    report = summarize(rows, questions)
    assert report["question_count"] == 2
    assert report["all_questions"]["ontology_rag"]["questions"] == 2
    assert report["all_questions"]["ontology_rag"]["refused"] == 1
    assert report["all_questions"]["ontology_rag"]["citation_accuracy"] is None
    assert report["all_questions"]["baseline"]["source_faithfulness"] is None
    assert report["ontology_supported_subset"]["methods"]["ontology_rag"]["questions"] == 1
    assert report["all_questions"]["ontology_rag"]["refusal_accuracy"] == 1.0
    assert report["all_questions"]["ontology_rag"]["refusal_accuracy_denominator"] == 1


def test_missing_method_is_not_a_complete_score():
    questions = [{"id": "q1", "ontology_coverage": "sufficient"}]
    rows = [{"question_id": "q1", "method": method, "outcome": "error", "source_count": 0,
             "verdict": None} for method in METHODS[:-1]]
    with pytest.raises(ValueError, match="every question"):
        summarize(rows, questions)


def test_invalid_judge_payload_is_rejected():
    with pytest.raises(ValueError):
        _validate_verdict({"correctness": "correct", "factual_claims": [], "citations": [],
                           "reason": "yes", "method": "ontology_rag"})
