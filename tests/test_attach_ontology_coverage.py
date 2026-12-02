import hashlib
import json

import pytest

from tools.attach_ontology_coverage import attach


def test_attach_keeps_all_questions_and_predeclares_subset(tmp_path):
    source = tmp_path / "questions.json"
    source.write_text(json.dumps({"questions": [
        {"id": "q1", "topic": "Topic one", "format": "blog_draft", "reference_review": {"answer": "Do not prompt with this"}},
        {"id": "q2", "topic": "Topic two", "format": "x_thread"},
    ]}))
    coverage = tmp_path / "coverage.json"
    coverage.write_text(json.dumps({
        "questions_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "release_id": "r1",
        "rows": [{"id": "q1", "topic": "Topic one", "format": "blog_draft", "status": "covered", "assertion_ids": ["a1"]},
                 {"id": "q2", "topic": "Topic two", "format": "x_thread", "status": "insufficient_evidence", "assertion_ids": []}],
    }))
    result = attach(source, coverage, tmp_path / "bound.json")
    assert [q["ontology_coverage"] for q in result["questions"]] == ["sufficient", "insufficient"]
    assert result["questions"][0]["reference_review"]["answer"] == "Do not prompt with this"
    assert result["coverage_release_id"] == "r1"


def test_attach_rejects_changed_questions(tmp_path):
    source = tmp_path / "questions.json"
    source.write_text(json.dumps({"questions": [{"id": "q1", "topic": "A", "format": "blog_draft"}]}))
    coverage = tmp_path / "coverage.json"
    coverage.write_text(json.dumps({
        "questions_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "release_id": "r1",
        "rows": [{"id": "q1", "topic": "B", "format": "blog_draft", "status": "covered"}],
    }))
    with pytest.raises(ValueError, match="changed"):
        attach(source, coverage, tmp_path / "bound.json")
